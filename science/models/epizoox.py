"""EpiZooX 单物种和联合词表。映射保留原始区域序号，只有模型 token 加偏移。"""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import shutil

import anndata as ad
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from science.atac.regions import COORD, intervals
from . import epizoo, inputs
from .history import directory, write_json
from .training import save, seed_all
from .weights import model_state, native_config, read_json, zoo_config


def restore(state, options):
    from epizoo.models.epizoo_x import EpiZooX, EpiZooXConfig

    cfg = native_config(EpiZooXConfig, zoo_config(state, options))
    for key in ("cca", "signal"):
        value = getattr(cfg, key + "_pos_weight")
        if value is not None:
            state.setdefault(key + "_loss_fn.pos_weight", torch.tensor(float(value)))
    with torch.device("meta"):
        model = EpiZooX(cfg)
    model.load_state_dict(state, assign=True)
    return model.float()


def regions(value):
    if hasattr(value, "var_names"):
        value = value.var_names
    return intervals(value)[COORD].reset_index(drop=True)


def names(table):
    return table.chrom + ":" + table.start.astype(str) + "-" + table.end.astype(str)


def _bed(table, path):
    table[COORD].to_csv(path, sep="\t", header=False, index=False)
    return str(path)


def _indices(value):
    if isinstance(value, (str, Path)):
        value = np.load(value) if str(value).endswith(".npy") else pd.read_csv(value)["idx"]
    return np.asarray(value, dtype=np.int64)


def _array(value):
    return np.load(value) if isinstance(value, (str, Path)) else np.asarray(value)


def _correspondence(target, anchor, chain, mapping, root, min_overlap):
    from epizoo.data.ccre import build_ccre_map

    def evidence(pairs, n, m, lifted, overlaps):
        for filename, source in (("lifted.bed.gz", lifted), ("overlap.tsv.gz", overlaps)):
            with open(source, "rb") as src, gzip.open(root / filename, "wb") as dest:
                shutil.copyfileobj(src, dest)

    if mapping is None:
        pairs = build_ccre_map(target, anchor, chain, min_overlap=min_overlap, evidence_callback=evidence)
    elif isinstance(mapping, dict):
        pairs = {int(i): int(j) for i, j in mapping.items()}
    else:
        table = pd.read_csv(mapping, sep="\t") if isinstance(mapping, (str, Path)) else mapping
        pairs = dict(zip(table.target_index.astype(int), table.reference_index.astype(int)))
    pd.DataFrame(pairs.items(), columns=["target_index", "reference_index"]).to_csv(
        root / "mapping.tsv.gz", sep="\t", index=False
    )
    return pairs


def _initialize(
    weights,
    target,
    out_dir,
    *,
    strategy,
    species,
    assembly,
    reference_species,
    reference_vocabulary,
    filter_index,
    chain,
    mapping,
    min_overlap,
    sequence_embeddings,
    seam,
    genome,
    fai,
    device,
    batch_size,
    seed,
    model_config,
    joint=False,
    anchor_species=None,
    anchor_assembly=None,
    frequency=None,
    cell_number=None,
):
    from epizoo.data.ccre import build_joint_ccre_maps, get_joint_ccre_count
    from epizoo.models.transfer import (
        transfer_epizoox_state_dict,
        transfer_epizoox_state_dict_with_map,
        transfer_epizoox_joint_state_dict,
    )
    from .sequences import extract_sequence_embeddings

    seed_all(seed)
    root = directory(out_dir)
    source = read_json(model_config) or {}
    target = regions(target)
    role = "partner" if joint else "target"
    roles = {role: dict(species=species, assembly=assembly)}
    new_bed = _bed(target, root / f"{role}.bed")
    if sequence_embeddings is None:
        seq = extract_sequence_embeddings(
            target, seam, genome=genome, fai=fai, device=device, batch_size=batch_size
        )
    else:
        seq = sequence_embeddings
    if isinstance(seq, ad.AnnData):
        axis = pd.Index(names(target))
        if not seq.obs_names.equals(axis):
            seq = seq[axis]
        seq = seq.obsm["X_seam"]
    seq = torch.as_tensor(_array(seq), dtype=torch.float32)
    if len(seq) != len(target):
        raise ValueError("SEAM rows must follow the target vocabulary.")
    state = model_state(weights)
    metadata = dict(method="epizoox", stage="initialized", strategy=strategy, roles=roles, seed=seed)
    if strategy == "de_novo":
        result = transfer_epizoox_state_dict(state, seq)
    else:
        anchor = regions(reference_vocabulary)
        if joint:
            _bed(anchor, root / "anchor.bed")
            inherited = source.get("roles", {}).get("target", {})
            if frequency is None and inherited.get("cell_number") and isinstance(model_config, (str, Path)):
                frequency = Path(model_config).with_name("target_df.npy")
                cell_number = inherited["cell_number"]
            roles["anchor"] = dict(
                species=anchor_species or reference_species or inherited.get("species"),
                assembly=anchor_assembly or inherited.get("assembly"),
            )
            if frequency is not None:
                np.save(root / "anchor_df.npy", _array(frequency))
                if cell_number is None:
                    raise ValueError("The supplied document frequencies need their corpus cell_number.")
                roles["anchor"]["cell_number"] = cell_number
        if filter_index is not None:
            idx = _indices(filter_index)
            anchor = anchor.iloc[idx].reset_index(drop=True)
            if joint:
                np.save(root / "anchor_filter.npy", idx)
                roles["anchor"]["filtered"] = True
        ref_bed = (
            str(root / "anchor.bed") if joint and filter_index is None else _bed(anchor, root / "reference.bed")
        )
        pairs = _correspondence(new_bed, ref_bed, chain, mapping, root, min_overlap)
        metadata.update(reference_species=reference_species, mapped=len(pairs))
        if joint:
            left, right = build_joint_ccre_maps(len(anchor), len(target), pairs)
            count = get_joint_ccre_count(left, right)
            shared = {right[i] for i in pairs}
            tables = []
            for key, table, tokens in (("anchor", anchor, left), ("partner", target, right)):
                ids = np.fromiter((tokens[i] for i in range(len(table))), dtype=np.int64)
                tables.append(
                    table.assign(
                        role=key,
                        species=roles[key]["species"],
                        assembly=roles[key]["assembly"],
                        original_index=idx if key == "anchor" and filter_index is not None else table.index,
                        joint_token=ids,
                        region=names(table),
                        category=np.where(pd.Series(ids).isin(shared), "shared", key + "_specific"),
                    )
                )
                np.save(root / f"{key}_tokens.npy", ids)
            pd.concat(tables, ignore_index=True).sort_values("joint_token", kind="stable").to_csv(
                root / "joint-members.tsv.gz", sep="\t", index=False
            )
            metadata.update(shared=len(shared), joint_tokens=count)
            result = transfer_epizoox_joint_state_dict(
                state, seq, left, right, source_species=reference_species
            )
        else:
            result = transfer_epizoox_state_dict_with_map(state, seq, pairs, source_species=reference_species)
    options = dict(source.get("architecture", source), vocab_size=result["ccre_emb.weight"].shape[0])
    model = restore(result, options)
    metadata["architecture"] = asdict(model.cfg)
    save(model.state_dict(), root / "model.pth")
    write_json(root / "training.json", metadata)


def initialize_epizoo_species_model(
    weights,
    target,
    out_dir,
    *,
    strategy,
    species,
    assembly,
    reference_species=None,
    reference_vocabulary=None,
    filter_index=None,
    chain=None,
    mapping=None,
    min_overlap=1,
    sequence_embeddings=None,
    seam=None,
    genome=None,
    fai=None,
    device="cuda",
    batch_size=32,
    seed=0,
    model_config=None,
):
    """初始化单物种权重，不训练。"""
    _initialize(**locals())


def initialize_epizoo_joint_model(
    weights,
    target,
    reference_vocabulary,
    out_dir,
    *,
    species,
    assembly,
    reference_species=None,
    anchor_species=None,
    anchor_assembly=None,
    filter_index=None,
    frequency=None,
    cell_number=None,
    chain=None,
    mapping=None,
    min_overlap=1,
    sequence_embeddings=None,
    seam=None,
    genome=None,
    fai=None,
    device="cuda",
    batch_size=32,
    seed=0,
    model_config=None,
):
    """以官方分支或已后训练单物种模型为锚点建立共享词表。"""
    _initialize(**locals(), strategy="joint", joint=True)


def axis_resolver(config, axis_files):
    files = axis_files or {}

    def resolve(name):
        if name in files:
            return Path(files[name])
        if isinstance(config, (str, Path)):
            return Path(config).with_name(name)
        raise KeyError(f"Supply axis_files[{name!r}] with the model configuration.")

    return resolve


def _joint_maps(resolve):
    return dict(
        ref_to_joint=dict(enumerate(np.load(resolve("anchor_tokens.npy")).tolist())),
        new_to_joint=dict(enumerate(np.load(resolve("partner_tokens.npy")).tolist())),
    )


def _rank(
    data,
    role,
    spec,
    resolve,
    *,
    layer=None,
    input_scale="counts",
    sentence_key=None,
    frequency=None,
    cell_number=None,
    vocabulary=None,
    filter_index=None,
    species_offset=0,
    refit=False,
    root=None,
):
    from epizoo.data.processing import compute_document_frequency

    datasets = data if isinstance(data, (list, tuple)) else [data]
    if sentence_key:
        return [row for a in datasets for row in inputs.read_sentences(a, sentence_key)]
    if filter_index is None and spec.get("filtered") and input_scale != "tfidf":
        filter_index = resolve(f"{role}_filter.npy")
    if filter_index is not None:
        filter_index = _indices(filter_index)
    if vocabulary is None:
        filtered = input_scale == "tfidf" and filter_index is None and spec.get("filtered")
        vocabulary = resolve("reference.bed" if filtered else f"{role}.bed")
    datasets = [inputs.matrix(a, vocabulary, layer) for a in datasets]
    if input_scale != "tfidf":
        if not refit and frequency is None and spec.get("cell_number"):
            frequency = resolve(f"{role}_df.npy")
        if refit or frequency is None:
            frequency = sum(compute_document_frequency(a.X) for a in datasets)
            cell_number = sum(a.n_obs for a in datasets)
        elif cell_number is None:
            cell_number = spec.get("cell_number")
        frequency = _array(frequency)
        if root is not None:
            np.save(root / f"{role}_df.npy", frequency)
            spec["cell_number"] = cell_number
    output = []
    for a in datasets:
        _, rows = inputs._prepare_matrix(
            a, "epizoo", role, frequency, cell_number, filter_index, 0, input_scale
        )
        output.extend(rows)
    return output


def _axis_files(root, resolve, roles):
    # 只保留推理所需的轴，同一文件系统中共享原始字节，不复制权重。
    import os

    for key in ("anchor", "partner") if "partner" in roles else ("target",):
        spec = roles[key]
        files = [f"{key}.bed"]
        if spec.get("filtered"):
            files.extend((f"{key}_filter.npy", "reference.bed"))
        if "partner" in roles:
            files.append(f"{key}_tokens.npy")
            if key == "anchor":
                files.append("joint-members.tsv.gz")
        for file in files:
            try:
                os.link(resolve(file), root / file)
            except OSError:
                shutil.copyfile(resolve(file), root / file)


def posttrain_epizoo_model(
    adata,
    weights,
    model_config,
    out_dir,
    *,
    steps=1000,
    partner=None,
    axis_files=None,
    layer=None,
    partner_layer=None,
    refit_frequency=False,
    frequency=None,
    cell_number=None,
    partner_frequency=None,
    partner_cell_number=None,
    batch_size=1,
    max_length=8192,
    cca_alpha=1.0,
    learning_rate=5e-5,
    warmup_steps=None,
    log_steps=1,
    save_steps=None,
    device="cuda",
    seed=0,
    native_options=None,
):
    """按物种准备语料，续训复用频率并新建原生优化器。"""
    from epizoo.data.datasets import CellDatasetX, CellDatasetJoint, collate_fn_x
    from epizoo.train.posttrain import EpiZooXPostTrainConfig, EpiZooXPostTrainer

    seed_all(seed)
    root, resolve = directory(out_dir), axis_resolver(model_config, axis_files)
    config = read_json(model_config)
    roles = config["roles"]
    joint = "partner" in roles
    key = "anchor" if joint else "target"
    if joint and partner is None:
        raise ValueError("Joint post-training needs both anchor and partner cells.")
    if (
        joint
        and config.get("reference_species")
        and not refit_frequency
        and frequency is None
        and not roles[key].get("cell_number")
    ):
        raise ValueError("Supply the reference frequency and cell_number or refit on this corpus.")
    _axis_files(root, resolve, roles)
    rows = _rank(
        adata,
        key,
        roles[key],
        resolve,
        layer=layer,
        root=root,
        refit=refit_frequency,
        frequency=frequency,
        cell_number=cell_number,
    )
    model = restore(model_state(weights), config["architecture"])
    options = dict(max_length=max_length, cca_alpha=cca_alpha, random_sample=True)
    if joint:
        other = _rank(
            partner,
            "partner",
            roles["partner"],
            resolve,
            layer=partner_layer,
            root=root,
            refit=refit_frequency,
            frequency=partner_frequency,
            cell_number=partner_cell_number,
        )
        dataset = CellDatasetJoint(
            rows + other, [0] * len(rows) + [1] * len(other), **_joint_maps(resolve), **options
        )
    else:
        dataset = CellDatasetX(rows, num_ccres=model.cfg.signal_vocab_size, **options)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_x)
    with TemporaryDirectory() as temp:
        params = dict(
            mode="sr_cca",
            lr=learning_rate,
            warmup_steps=steps // 5 if warmup_steps is None else warmup_steps,
            log_steps=log_steps,
            save_steps=save_steps or steps,
            keep_last=steps,
            freeze_seq_emb=True,
        )
        params.update(native_options or {})
        cfg = EpiZooXPostTrainConfig(
            **params,
            output_dir=str(root),
            device=device,
            max_steps=steps,
            log_file=str(Path(temp) / "native.csv"),
        )
        trainer = EpiZooXPostTrainer(model, loader, cfg)
        metadata = dict(
            config,
            stage="posttrained",
            steps=steps,
            batch_size=batch_size,
            max_length=max_length,
            seed=seed,
            cca_alpha=cca_alpha,
            training=dict(asdict(cfg), output_dir=".", log_file="training.csv"),
        )
        result = epizoo.train_and_save(trainer, root, metadata)
        if not result["optimizer_updates"]:
            metadata["stage"] = config["stage"]
            if config["stage"] == "initialized" and not joint and config.get("mapped"):
                shutil.copyfile(resolve("mapping.tsv.gz"), root / "mapping.tsv.gz")
            write_json(root / "training.json", metadata)


def inference_data(adata, config, model_config, role, max_length, batch_size, params, axis_files=None):
    from epizoo.data.datasets import InferenceCellDatasetX, InferenceCellDatasetJoint, inference_collate_fn_x

    resolve = axis_resolver(model_config, axis_files)
    roles = config["roles"]
    if "partner" not in roles:
        role = "target"
    elif role not in ("anchor", "partner"):
        raise ValueError("Choose anchor or partner for the joint model.")
    initialized = config.get("stage") == "initialized"
    if initialized and (not config.get("mapped") or role != "target"):
        raise ValueError("This initialization needs post-training before inference.")
    rows = _rank(adata, role, roles[role], resolve, **params)
    if initialized:
        indices = pd.read_csv(resolve("mapping.tsv.gz"), sep="\t", usecols=["target_index"])
        mapped = set(indices.target_index + 4)
        rows = [[token for token in row if token in mapped] for row in rows]
    if role == "target":
        dataset = InferenceCellDatasetX(rows, max_length=max_length)
    else:
        dataset = InferenceCellDatasetJoint(
            rows, 0 if role == "anchor" else 1, max_length=max_length, **_joint_maps(resolve)
        )
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=inference_collate_fn_x)
    return loader, role, np.fromiter(map(len, rows), dtype=int)


def embed(adata, weights, config, model_config, role, device, max_length, batch_size, params, axis_files=None):
    from .inference import embed as extract

    loader, role, counts = inference_data(
        adata, config, model_config, role, max_length, batch_size, params, axis_files
    )
    model = restore(model_state(weights), config["architecture"])
    output = extract(adata, model, "epizoo", loader, device)
    output.obs["informative_ccres"] = counts
    output.obs["epizoo_role"] = role
    for key in ("species", "assembly"):
        if config["roles"][role].get(key) is not None:
            output.obs["epizoo_" + key] = config["roles"][role][key]
    return output
