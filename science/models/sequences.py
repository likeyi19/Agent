"""SEAM 和 EpiZooSeq 的输入轴、原生训练、预测及独立解释。"""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch.utils.data import DataLoader

from science.progress import batches
from .epizoo import train_and_save
from .epizoox import regions, names
from .history import directory
from .training import seed_all
from .weights import model_state, native_config

CONFIG = str(Path(__file__).resolve().parents[2] / "third_party/epizoo/config/SEAM_config")


def load_seam(weights):
    from epizoo.models.seam import SEAM, SEAMConfig

    state = model_state(weights)
    model = SEAM(SEAMConfig(CONFIG, emb_dim=state["proj.weight"].shape[0]))
    model.load_state_dict(state, assign=True)
    return model.float()


def _dna(source, genome=None, fai=None):
    """区间沿用原坐标。FASTA 和直接序列保留记录顺序。"""
    if isinstance(source, pd.DataFrame) and "sequence" in source:
        data = source.reset_index(drop=True).copy()
        if "sequence_id" not in data:
            data["sequence_id"] = source.index.astype(str)
        return data
    if genome is not None or isinstance(source, pd.DataFrame):
        from epizoo.data.ccre import extract_dna_sequences

        table = regions(source)
        keys = names(table)
        dna = extract_dna_sequences(genome, keys.tolist(), fai_path=fai, on_error="raise", show_progress=False)
        if any(len(seq) != length for seq, length in zip(dna, table.end - table.start)):
            raise ValueError("Region extends beyond its reference contig.")
        ids = source.sequence_id if isinstance(source, pd.DataFrame) and "sequence_id" in source else keys
        return table.assign(sequence_id=np.asarray(ids), sequence=dna)
    if isinstance(source, (str, Path)):
        if (
            isinstance(source, Path)
            or "/" in source
            or str(source).lower().endswith((".fa", ".fasta", ".fna", ".gz"))
        ):
            import pysam

            with pysam.FastxFile(str(source)) as stream:
                return pd.DataFrame(
                    [(row.name, row.sequence.upper()) for row in stream], columns=["sequence_id", "sequence"]
                )
        source = [source]
    if isinstance(source, dict):
        return pd.DataFrame(dict(sequence_id=list(source), sequence=list(source.values())))
    return pd.DataFrame(dict(sequence_id=[str(i) for i in range(len(source))], sequence=list(source)))


def _loader(sequences, batch_size, max_tokens, targets=None, *, lengths=None):
    from epizoo.data.datasets import SEAMDataset, collate_fn_seam

    class MeasuredDataset(SEAMDataset):
        def encode(self, idx, *, offsets=False):
            encoded = super().encode(idx, offsets=offsets)
            n = encoded["input_ids"].shape[-1]
            if n == self.max_length:
                n = len(self.tokenizer(self.sequences[idx], truncation=False)["input_ids"])
            lengths[idx] = n
            return encoded

    dataset_class = SEAMDataset if lengths is None else MeasuredDataset
    dataset = dataset_class(sequences, CONFIG, signals=targets, max_length=max_tokens)
    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn_seam, shuffle=targets is not None)


def extract_sequence_embeddings(
    sequences, seam, *, genome=None, fai=None, device="cuda", batch_size=32, max_tokens=512, use_amp=True
):
    from epizoo.inference.embeddings import extract_seq_embeddings

    model = load_seam(seam)
    data = regions(sequences) if genome is not None else _dna(sequences)
    output = np.empty((len(data), model.cfg.emb_dim), dtype=np.float32)
    # 分段读取参考序列，沿用相同的 tokenizer，不在内存保留全词表 DNA。
    size = max(batch_size, 4096)
    loader = None
    for start in batches(range(0, len(data), size)):
        part = data.iloc[start : start + size]
        seq = (_dna(part, genome, fai) if genome is not None else part).sequence.tolist()
        if loader is None:
            loader = _loader(seq, batch_size, max_tokens)
        else:
            loader.dataset.sequences = seq
        output[start : start + len(seq)] = extract_seq_embeddings(
            model, loader, device=device, use_amp=use_amp, show_progress=False
        )
    obs = data.drop(columns="sequence", errors="ignore")
    obs.index = pd.Index((names(data) if genome is not None else data.sequence_id.astype(str)).to_numpy())
    return ad.AnnData(obs=obs, obsm={"X_seam": output})


def _model(embeddings, config, weights, *, fresh=False):
    from epizoo.models.epizoo_seq import EpiZooSeq, EpiZooSeqConfig

    state = model_state(weights)
    options = dict(config, cfg_path=CONFIG)
    if fresh:
        options.setdefault("seq_emb_dim", state["proj.weight"].shape[0])
    else:
        width, inputs = state["head.0.weight"].shape
        options.setdefault("hidden_dim", width)
        options.setdefault("seq_emb_dim", inputs - embeddings.shape[1])
    model = EpiZooSeq(embeddings, native_config(EpiZooSeqConfig, options))
    (model.seam if fresh else model).load_state_dict(state, assign=True)
    return model.float()


def _bundle(weights, heldout=None):
    # 只读权重和数据，始终使用项目中随原生包提供的 tokenizer 和代码。
    with ZipFile(weights) as bundle:
        metadata = json.loads(bundle.read("model.json"))
        if heldout is not None and "heldout.tsv" in bundle.namelist():
            with bundle.open("heldout.tsv") as source:
                heldout.update(
                    pd.read_csv(source, sep="\t", index_col=0, dtype=str, keep_default_na=False)[
                        "split"
                    ].to_dict()
                )
        with bundle.open("group-embeddings.npy") as stream:
            vectors = np.load(stream, allow_pickle=False)
        with bundle.open("checkpoint.pth") as stream:
            state = torch.load(stream, map_location="cpu", weights_only=True)
    return _model(vectors, metadata["architecture"], state), metadata


def _write_bundle(root, model, metadata, heldout=None):
    checkpoint = root / "model.pth"
    path = root / "epizooseq.zip"
    with ZipFile(path.with_suffix(".part"), "w") as bundle:
        bundle.writestr("model.json", json.dumps(metadata, ensure_ascii=False))
        if heldout:
            excluded = pd.Series(heldout, name="split").rename_axis("sequence_id")
            bundle.writestr("heldout.tsv", excluded.to_csv(sep="\t"))
        with bundle.open("group-embeddings.npy", "w", force_zip64=True) as stream:
            np.save(stream, model.cell_type_emb.detach().cpu().numpy(), allow_pickle=False)
        for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
            bundle.write(Path(CONFIG) / name, "SEAM_config/" + name)
        bundle.write(checkpoint, "checkpoint.pth")
    path.with_suffix(".part").replace(path)
    checkpoint.unlink()


def package_epizooseq(
    weights, group_embeddings, groups, measurement, out_dir, *, species=None, max_tokens=512, architecture=None
):
    """为独立原生权重附上组向量与标签，生成可继续使用的单文件模型。"""
    from .training import save

    root = directory(out_dir)
    matrix = (
        np.load(group_embeddings) if isinstance(group_embeddings, (str, Path)) else np.asarray(group_embeddings)
    )
    if len(matrix) != len(groups):
        raise ValueError("Supply one ordered embedding per group.")
    model = _model(matrix, architecture or {}, weights)
    cfg = asdict(model.cfg)
    cfg.pop("cfg_path")
    save(model.state_dict(), root / "model.pth")
    _write_bundle(
        root,
        model,
        dict(
            architecture=cfg,
            groups=list(groups),
            measurement=measurement,
            cell_context_species=species,
            max_tokens=max_tokens,
        ),
    )


def _targets(adata, groups, groupby, layer):
    data = adata.X if layer is None else adata.layers[layer]
    if groupby is None:
        indices = adata.obs_names.get_indexer(groups)
        if (indices < 0).any():
            raise ValueError("Group names must match the prepared signal rows.")
        matrix = data[indices]
        return (matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)).T
    codes = pd.Index(groups).get_indexer(adata.obs[groupby].astype("string"))
    cells = np.flatnonzero(codes >= 0)
    membership = sparse.csr_matrix(
        (np.ones(len(cells)), (codes[cells], cells)), shape=(len(groups), adata.n_obs)
    )
    totals = membership @ data
    totals = totals.toarray() if sparse.issparse(totals) else totals
    size = totals.sum(axis=1)
    if (size == 0).any():
        raise ValueError("Every requested group needs observed counts for CPM.")
    # 分母包含所有实测区域，包括后续留出的验证和测试区域。
    return (totals * (1e6 / size[:, None])).T


def train_regulatory_sequence_model(
    adata,
    genome,
    out_dir,
    *,
    groupby=None,
    groups=None,
    embeddings=None,
    use_rep="X_epizoo",
    group_embeddings=None,
    layer=None,
    seam=None,
    weights=None,
    species=None,
    measurement=None,
    fai=None,
    split_key=None,
    train_value="train",
    coordinate_columns=None,
    previous_regions=None,
    reuse_holdout=True,
    training_mask=None,
    validation_chromosomes=None,
    test_chromosomes=None,
    epochs=20,
    batch_size=64,
    max_tokens=None,
    warmup_epochs=None,
    seed=0,
    device="cuda",
    architecture=None,
    native_options=None,
):
    from epizoo.inference.embeddings import compute_cell_type_embeddings
    from epizoo.train.seq import EpiZooSeqTrainer, EpiZooSeqTrainConfig

    seed_all(seed)
    root = directory(out_dir)
    heldout = {}
    if groupby or measurement == "CPM":
        measurement = "pseudobulk_peak_count_cpm"
    if weights is not None:
        model, meta = _bundle(weights, heldout if reuse_holdout else None)
        if meta["measurement"] == "CPM":
            meta["measurement"] = "pseudobulk_peak_count_cpm"
        groups = meta["groups"]
        if measurement and measurement != meta["measurement"]:
            raise ValueError("Use the measurement scale of the selected model.")
        max_tokens = max_tokens or meta["max_tokens"]
    else:
        labels = adata.obs[groupby].astype("string") if groupby else adata.obs_names
        groups = list(map(str, groups if groups is not None else pd.unique(labels.dropna())))
        if group_embeddings is not None:
            vectors = (
                np.load(group_embeddings)
                if isinstance(group_embeddings, (str, Path))
                else np.asarray(group_embeddings)
            )
        else:
            cells = adata if embeddings is None else embeddings
            if groupby:
                keep = labels.isin(groups)
                cells = cells[adata.obs_names[keep]]
                cell_labels = labels[keep].to_numpy()
            else:
                cell_labels = cells.obs_names
            vectors = compute_cell_type_embeddings(
                cells.obsm[use_rep], cell_labels, label_order=groups, return_numpy=True
            )
        if len(vectors) != len(groups):
            raise ValueError("Supply one ordered embedding per group.")
        model = _model(vectors, architecture or {}, seam, fresh=True)
        cfg = asdict(model.cfg)
        cfg.pop("cfg_path")
        meta = dict(
            architecture=cfg,
            groups=groups,
            cell_context_species=species,
            measurement=measurement or "observed",
        )
        max_tokens = max_tokens or 512
    meta["max_tokens"] = max_tokens
    targets = _targets(adata, groups, groupby, layer)
    peaks = regions(adata.var[list(coordinate_columns)] if coordinate_columns else adata)
    peaks["sequence_id"] = names(peaks)
    if (
        split_key is None
        and validation_chromosomes is None
        and test_chromosomes is None
        and "split" in adata.var
    ):
        split_key = "split"
    if split_key:
        peaks["split"] = adata.var[split_key].to_numpy()
    else:
        peaks["split"] = pd.Series(train_value, index=peaks.index, dtype=object)
        for values, key in [(validation_chromosomes, "validation"), (test_chromosomes, "test")]:
            peaks.loc[peaks.chrom.isin(values or []), "split"] = key
    if (
        not peaks.sequence_id.is_unique
        and peaks.groupby("sequence_id").split.nunique(dropna=False).gt(1).any()
    ):
        raise ValueError("The same genomic interval occurs in different splits.")
    if previous_regions is not None:
        prior = (
            previous_regions
            if isinstance(previous_regions, pd.DataFrame)
            else pd.read_csv(previous_regions, sep="\t")
        )
        hold = prior.loc[prior.split.ne(train_value)]
        heldout.update(zip(hold.sequence_id, hold.split))
    train = peaks.split.eq(train_value).fillna(False) & ~peaks.sequence_id.isin(heldout)
    if heldout:
        peaks["split"] = peaks.sequence_id.map(heldout).fillna(peaks.split.astype(object))
    heldout.update(zip(peaks.sequence_id[~train], peaks.split[~train]))
    if training_mask is not None:
        mask = adata.var[training_mask] if isinstance(training_mask, str) else training_mask
        if isinstance(mask, pd.Series):
            mask = mask.reindex(adata.var_names).to_numpy(dtype=bool, na_value=False)
        train &= np.asarray(mask, dtype=bool)
    peaks["used_for_training"] = train
    train = train.to_numpy(dtype=bool)
    peaks.to_csv(root / "regions.tsv.gz", sep="\t", index=False)
    if groupby:
        obs = adata.obs[groupby]
        obs[obs.astype("string").isin(groups)].to_csv(root / "cells.tsv.gz", sep="\t")
    dna = _dna(peaks.loc[train], genome, fai)
    loader = _loader(dna.sequence.tolist(), batch_size, max_tokens, targets[train])
    if warmup_epochs is None:
        warmup_epochs = 0 if weights is not None else 1
    with TemporaryDirectory() as temp:
        params = dict(lr_backbone=1e-5, save_epochs=epochs, keep_last=epochs)
        params.update(native_options or {})
        cfg = EpiZooSeqTrainConfig(
            **params,
            epochs=epochs,
            warmup_epochs=warmup_epochs,
            device=device,
            output_dir=str(root),
            log_file=str(Path(temp) / "native.csv"),
        )
        trainer = EpiZooSeqTrainer(model, loader, cfg)
        if weights is not None:
            trainer.phase_name = "specialization"
        info = dict(
            meta,
            method="epizooseq",
            steps=epochs * len(loader),
            seed=seed,
            batch_size=batch_size,
            training=dict(asdict(cfg), output_dir=".", log_file="training.csv"),
        )
        train_and_save(trainer, root, info)
    _write_bundle(root, model, meta, heldout)


def _groups(meta, groups):
    axis = meta["groups"]
    return axis if groups is None else list(groups), (
        list(range(len(axis))) if groups is None else [axis.index(name) for name in groups]
    )


def predict_regulatory_sequences(
    weights,
    sequences,
    *,
    genome=None,
    fai=None,
    groups=None,
    max_tokens=None,
    batch_size=64,
    use_amp=True,
    device="cuda",
):
    from epizoo.inference.seq import predict_seq_accessibility

    model, meta = _bundle(weights)
    table = _dna(sequences, genome, fai)
    limit = max_tokens or meta["max_tokens"]
    lengths = np.empty(len(table), dtype=int)
    loader = _loader(table.sequence.tolist(), batch_size, limit, lengths=lengths)
    selected, indices = _groups(meta, groups)
    values = predict_seq_accessibility(model, batches(loader), device=device, use_amp=use_amp, show_progress=False)
    table["token_count"] = lengths
    table["used_tokens"] = table.token_count.clip(upper=limit)
    return dict(
        predictions=pd.DataFrame(values["preds"][:, indices], index=table.sequence_id, columns=selected),
        sequences=table,
        context=meta,
    )


def predict_genomic_track(
    weights, genome, chrom, start, end, *, fai=None, groups=None, device="cuda", max_tokens=None, options=None
):
    from epizoo.inference.track import predict_genomic_track as predict

    model, meta = _bundle(weights)
    selected, indices = _groups(meta, groups)
    data = predict(
        model,
        (genome, fai),
        chrom,
        start,
        end,
        group_indices=indices,
        max_tokens=max_tokens or meta["max_tokens"],
        device=device,
        **(options or {}),
    )
    track = pd.DataFrame(
        data["accessibility"], index=pd.Index(data["positions"], name="position"), columns=selected
    )
    windows = pd.DataFrame(
        {
            k: data[k]
            for k in (
                "centers",
                "starts",
                "ends",
                "forward_sequences",
                "reverse_sequences",
                "forward_token_counts",
                "reverse_token_counts",
            )
        }
    )
    windows["chrom"] = chrom
    windows["sequence_id"] = chrom + ":" + windows.starts.astype(str) + "-" + windows.ends.astype(str)
    windows.rename(columns={"starts": "start", "ends": "end", "forward_sequences": "sequence"}, inplace=True)
    from science.atac.regions import chrom_sizes

    windows["contig_length"] = chrom_sizes(fai or str(genome) + ".fai")[chrom]
    context = dict(
        meta,
        chrom=chrom,
        start=start,
        end=end,
        **{k: data[k] for k in ("window_size", "step_size", "coverage_radius")},
    )
    return dict(
        track=track,
        coverage=pd.Series(data["coverage"], index=track.index, name="coverage"),
        windows=windows,
        context=context,
        **{
            k: pd.DataFrame(data[k + "_predictions"], index=windows.centers, columns=selected)
            for k in ("forward", "reverse", "averaged")
        },
    )


def interpret_regulatory_sequences(
    weights,
    sequences,
    target,
    *,
    genome=None,
    fai=None,
    max_tokens=None,
    n_steps=50,
    smooth_sigma=1.0,
    crop=None,
    internal_batch_size=None,
    device="cuda",
):
    from epizoo.inference.seq import run_seq_attribution
    from transformers import AutoTokenizer

    model, meta = _bundle(weights)
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(CONFIG, trust_remote_code=True)
    frames = []
    data = _dna(sequences, genome, fai)
    for row in batches(data.itertuples(), len(data)):
        out = run_seq_attribution(
            model,
            tokenizer,
            row.sequence,
            target,
            meta["groups"],
            device=device,
            max_length=max_tokens or meta["max_tokens"],
            n_steps=n_steps,
            smooth_sigma=smooth_sigma,
            crop=crop,
            internal_batch_size=internal_batch_size,
        )
        selected = np.zeros(len(row.sequence), dtype=bool)
        selected[slice(*crop) if crop else slice(None)] = True
        position = np.arange(len(row.sequence))
        location = {}
        if hasattr(row, "chrom") and hasattr(row, "start"):
            location = dict(chrom=row.chrom, genomic_position=row.start + position)
            if hasattr(row, "contig_length"):
                genomic = pd.array(location["genomic_position"], dtype="Int64")
                genomic[(genomic < 0) | (genomic >= row.contig_length)] = pd.NA
                location["genomic_position"] = genomic
        informative = out["full_informative"]
        if "genomic_position" in location:
            informative = informative & pd.notna(location["genomic_position"])
        frames.append(
            pd.DataFrame(
                dict(
                    sequence_id=row.sequence_id,
                    target=target,
                    position=position,
                    **location,
                    base=list(row.sequence),
                    score=out["full_scores"],
                    selected=selected,
                    represented=out["full_represented"],
                    informative=informative,
                    unknown=out["full_unknown"],
                    token_count=out["token_count"],
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def evaluate_regulatory_predictions(
    predictions,
    observed,
    *,
    track=False,
    condition=None,
    chrom=None,
    layer=None,
    multiplier=1000.0,
    split_key=None,
    sequences=None,
    group_key=None,
    coordinate_columns=None,
):
    """按真实序列或位置和分组对齐观测，返回参与各项评价的记录和分母。"""
    from epizoo.inference.track import compare_genomic_track, read_genomic_bigwig
    from scipy.stats import pearsonr
    from epizoo.metrics.correlations import pearson_corr_log

    key = "position" if track else "sequence_id"
    if sequences is not None:
        coordinates = pd.Series(names(regions(sequences)).to_numpy(), index=sequences.sequence_id.astype(str))
        predictions = predictions.set_axis(coordinates.loc[predictions.index.astype(str)].to_numpy())
    predicted = (
        predictions.rename_axis(key)
        .reset_index()
        .melt(id_vars=key, var_name="condition", value_name="prediction")
    )
    if isinstance(observed, ad.AnnData):
        # 只取有预测的观测行列，避免整张实测矩阵转为稠密表。
        ids = observed.var_names
        if coordinate_columns or sequences is not None:
            ids = pd.Index(
                names(regions(observed.var[list(coordinate_columns)] if coordinate_columns else observed))
            )
        groups = observed.obs[group_key].astype(str) if group_key else observed.obs_names
        keep = ids.isin(predictions.index.astype(str))
        rows = groups.isin(predictions.columns.astype(str))
        observed = observed[rows, keep]
        x = observed.X if layer is None else observed.layers[layer]
        matrix = x.toarray() if sparse.issparse(x) else np.asarray(x)
        frame = pd.DataFrame(matrix.T, columns=groups[rows])
        frame[key] = ids[keep]
        if split_key:
            frame[split_key] = observed.var[split_key].to_numpy()
        observed = frame.melt(
            id_vars=[key] + ([split_key] if split_key else []), var_name="condition", value_name="value"
        )
    elif isinstance(observed, (str, Path)):
        if str(observed).lower().endswith((".bw", ".bigwig")):
            start, stop = int(predictions.index.min()), int(predictions.index.max()) + 1
            observed = pd.DataFrame(
                dict(
                    position=np.arange(start, stop),
                    condition=condition,
                    value=read_genomic_bigwig(observed, chrom, start, stop),
                )
            )
        else:
            observed = pd.read_csv(observed, sep="\t", dtype={"sequence_id": str, "condition": str})
    if chrom is not None and "chrom" in observed:
        observed = observed.loc[observed.chrom == chrom]
    if not track and (key not in observed or sequences is not None and "chrom" in observed):
        observed = observed.assign(sequence_id=names(observed))
    predicted["condition"] = predicted["condition"].astype(str)
    predicted[key] = predicted[key].astype(int if track else str)
    observed = observed.astype({key: int if track else str, "condition": str})
    pairs = predicted.merge(observed, on=[key, "condition"], validate="one_to_one").dropna(
        subset=["value", "prediction"]
    )
    if pairs.empty:
        raise ValueError("No matching observed and predicted identities and groups.")
    stats = []

    def summarize(block, scope, **fields):
        x, y = (block[col].to_numpy(dtype=float) for col in ["prediction", "value"])
        if track:
            stats.append(dict(scope=scope, **fields, **compare_genomic_track(x, y)))
        else:
            a, b = (np.log1p(multiplier * np.maximum(values, 0)) for values in (x, y))
            pcc = None
            if len(a) > 1 and np.ptp(a) and np.ptp(b):
                pcc = (
                    pearson_corr_log(x, y, multiplier=multiplier)
                    if scope == "global"
                    else float(pearsonr(a, b).statistic)
                )
            stats.append(dict(scope=scope, n=len(a), pcc=pcc, **fields))

    splits = pairs.groupby(split_key, observed=True, sort=False) if split_key else [(None, pairs)]
    for split, block in splits:
        if not track:
            summarize(block, "global", split=split)
        for label, values in block.groupby("condition", observed=True, sort=False):
            summarize(values, "condition", split=split, condition=label)
        if not track:
            # 全部区域按组聚合一次，避免每个峰都调用一次 scipy。
            x, y = (np.log1p(multiplier * block[col].clip(lower=0)) for col in ("prediction", "value"))
            by = block[key]
            a, b = x - x.groupby(by).transform("mean"), y - y.groupby(by).transform("mean")
            denom = np.sqrt((a * a).groupby(by).sum() * (b * b).groupby(by).sum())
            pcc = (a * b).groupby(by).sum() / denom.replace(0, np.nan)
            frame = pd.DataFrame(dict(scope="sequence", split=split, n=by.value_counts(), pcc=pcc))
            stats.extend(frame.rename_axis(key).reset_index().to_dict("records"))
    return dict(metrics=pd.DataFrame(stats), matched=pairs)


def attribution_candidates(attributions, *, mode="activator", top_k=5, window_size=15):
    from epizoo.inference.seq import extract_top_motifs_for_meme

    modes = ("activator", "repressor") if mode == "both" else (mode,)
    rows = []
    for (seq, target), frame in attributions.groupby(["sequence_id", "target"], sort=False, observed=True):
        data = frame.loc[frame.selected].sort_values("position")
        if data.empty:
            continue
        left = int(data.position.iloc[0])
        for sign in modes:
            hits = extract_top_motifs_for_meme(
                "".join(data.base),
                data.score.to_numpy(),
                top_k,
                window_size,
                sign,
                structured=True,
                eligible=data.informative.to_numpy(),
            )
            for hit in hits:
                for key in ("start", "end", "peak_index"):
                    hit[key] += left
                if "genomic_position" in data:
                    hit.update(
                        chrom=data.chrom.iloc[0],
                        genomic_peak=data.genomic_position.iloc[hit["peak_index"] - left],
                    )
                rows.append(dict(id=f"Q{len(rows)+1}", sequence_id=seq, target=target, **hit))
    columns = [
        "id",
        "sequence_id",
        "target",
        "mode",
        "rank",
        "peak_index",
        "start",
        "end",
        "sequence",
        "query",
        "score",
    ]
    if "genomic_position" in attributions:
        columns.extend(["chrom", "genomic_peak"])
    return pd.DataFrame(rows, columns=columns)


def iupac2meme(queries, out_dir, *, numseqs=20, pseudo=0.0):
    """保留原始顺序和每个候选的独立 ID。"""
    import subprocess

    if not isinstance(queries, pd.DataFrame):
        data = _dna(queries)
        queries = pd.DataFrame(dict(query=data.sequence, id=[f"Q{i+1}" for i in range(len(data))]))
    if queries.empty:
        raise ValueError("No informative motif queries were selected.")
    args = ["iupac2meme", "-dna", "-nosort", "-named", "-numseqs", str(numseqs), "-pseudo", str(pseudo)]
    for query, name in zip(queries["query"], queries["id"]):
        args.extend([query, str(name)])
    with (Path(out_dir) / "queries.meme").open("wb") as stream:
        subprocess.run(args, check=True, stdout=stream)


def align_attribution_matches(candidates, matches):
    """保留没有命中的候选，区分候选窗口和 Tomtom 实际对齐区间。"""
    if isinstance(matches, (str, Path)):
        matches = pd.read_csv(matches, sep="\t", comment="#")
    result = candidates.merge(matches, left_on="id", right_on="Query_ID", how="left", sort=False)
    result["aligned_start"] = (result.start + (-result.Optimal_offset).clip(lower=0)).where(
        result.Overlap.notna()
    )
    result["aligned_end"] = result.aligned_start + result.Overlap
    if "genomic_peak" in result:
        origin = result.genomic_peak - result.peak_index
        result["genomic_aligned_start"] = origin + result.aligned_start
        result["genomic_aligned_end"] = origin + result.aligned_end
    return result
