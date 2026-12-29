"""原生 EpiZoo 变异评分。一个参考细胞轴，多个人群，各自保留方向和排名。"""

from pathlib import Path
import json

import h5py
import numpy as np
import pandas as pd

from . import epizoo, epizoox, inference, inputs
from .sequences import CONFIG, load_seam
from .training import seed_all
from .weights import model_state, read_json


def _records(value, maf_cancer_type):
    from epizoo.data.variants import read_variants

    if isinstance(value, (str, Path)):
        return read_variants(value, maf_cancer_type=maf_cancer_type)
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    return [value] if isinstance(value, dict) else value


def _populations(adata, groupby, groups):
    if groupby is None:
        return {"all": np.arange(adata.n_obs)}
    values = adata.obs[groupby].astype("string")
    if groups is None:
        groups = values.dropna().unique()
    return {str(key): np.flatnonzero(values.eq(str(key)).fillna(False).to_numpy(dtype=bool)) for key in groups}


def score_dna_variants(
    adata,
    variants,
    weights,
    seam,
    out_dir,
    *,
    method="epizoo",
    species="human",
    model_config=None,
    vocabulary=None,
    decoder_vocabulary=None,
    frequency=None,
    filter_index=None,
    cell_number=None,
    species_offset=700460,
    layer=None,
    input_scale="counts",
    sentence_key=None,
    genome=None,
    fai=None,
    cancer_column=None,
    cancer_label=None,
    maf_cancer_type=None,
    maf_deduplication=False,
    groupby=None,
    groups=None,
    top_k=200,
    window_size=10,
    eps=1e-6,
    max_tokens=512,
    max_length=8192,
    batch_size=8,
    axis_files=None,
    return_predictions=False,
    device="cuda",
    use_amp=True,
    seed=0,
):
    from epizoo.data.variants import prepare_variants
    from epizoo.inference.mutations import score_mutations_loa

    seed_all(seed)
    root = Path(out_dir)
    config = read_json(model_config) or {}
    if method == "epizoox":
        if config.get("stage") == "initialized":
            raise ValueError("The initialized decoder has not been post-trained for variant scoring.")
        if "partner" in config["roles"]:
            raise ValueError("A joint token may have several genomic members. Select a single decoder axis.")
        species = config["roles"]["target"].get("species") or species
        if vocabulary is None and (decoder_vocabulary is None or not sentence_key):
            vocabulary = epizoox.axis_resolver(model_config, axis_files)("target.bed")
    axis = epizoox.regions(decoder_vocabulary if decoder_vocabulary is not None else vocabulary)
    if decoder_vocabulary is None and filter_index is not None:
        axis = axis.iloc[epizoox._indices(filter_index)]
    candidates = prepare_variants(
        _records(variants, maf_cancer_type),
        epizoox.names(axis).tolist(),
        genome,
        fai,
        maf_deduplication=maf_deduplication,
    )
    mutations = candidates["scored_candidates"]
    populations = _populations(adata, groupby, groups)
    settings = dict(
        frequency=frequency,
        filter_index=filter_index,
        cell_number=cell_number,
        species_offset=species_offset,
        vocabulary=vocabulary,
        layer=layer,
        input_scale=input_scale,
        sentence_key=sentence_key,
    )
    if not mutations or not populations:
        (root / "variant-evidence.json").write_text(json.dumps(candidates, ensure_ascii=False))
        return pd.DataFrame(columns=["population", "id", "ccre", "score", "directional_loa", "rank"])
    state = model_state(weights)
    if method == "epizoox":
        model = epizoox.restore(state, config["architecture"])
        loader, _, _ = epizoox.inference_data(
            adata, config, model_config, "target", max_length, batch_size, settings, axis_files
        )
        width = model.cfg.signal_vocab_size
    else:
        _, rows = inputs.prepare(adata, method, species, **settings)
        if method == "epizoo_cancer":
            model, ids, _ = epizoo.cancer_model(adata, state, config, device, cancer_column, cancer_label)
            loader = epizoo.cancer_loader(rows, ids, max_length, batch_size)
        else:
            loader = inference.inference_loader(method, rows, species, max_length, batch_size)
            model = epizoo.load_model(
                state, device, config.get("architecture", config), lora=config.get("lora")
            )
        width = getattr(model.cfg, species + "_vocab_size")
    if len(axis) != width:
        raise ValueError("Provide the decoder's ordered cCRE axis or the full vocabulary and matching filter.")
    results = score_mutations_loa(
        model,
        load_seam(seam),
        loader,
        mutations,
        CONFIG,
        device=device,
        max_length=max_tokens,
        window_size=window_size,
        top_k=top_k,
        eps=eps,
        use_amp=use_amp,
        return_encoding=True,
        return_predictions=return_predictions,
        show_progress=False,
        populations=populations,
    )
    records = []
    with h5py.File(root / "cell-effects.h5", "w") as out:
        out.create_dataset("cell_id", data=np.asarray(adata.obs_names, dtype=object), dtype=h5py.string_dtype())
        for j, (group, indices) in enumerate(populations.items()):
            pop = out.create_group(f"populations/{j}")
            pop.attrs["name"] = group
            pop["cell_indices"] = indices
        for i, (variant, result) in enumerate(zip(mutations, results, strict=True)):
            variant["encoding"] = result["encoding_evidence"]
            hit = out.create_group(f"matches/{i}")
            for key, values in result["metrics"].items():
                hit[key] = values
            if return_predictions:
                if i == 0:
                    out["ref_pred"] = result["ref_pred"]
                hit["alt_pred"] = result["alt_pred"]
            hit["delta_embedding"] = result["delta_embedding"]
            for j, (group, indices) in enumerate(populations.items()):
                summary = result["populations"][group]
                chosen = summary["sensitive_indices"]
                hit[f"sensitive_{j}"] = chosen
                records.append(
                    dict(
                        population=group,
                        cells=len(indices),
                        selected=len(chosen),
                        match=i,
                        **{
                            k: v
                            for k, v in variant.items()
                            if isinstance(v, (str, float, int))
                            and (k not in ("ref_sequence", "alt_sequence") or not variant.get("pos"))
                        },
                        **{k: v for k, v in summary.items() if k != "sensitive_indices"},
                    )
                )
    candidates["parameters"] = dict(
        method=method,
        species=species,
        window_size=window_size,
        top_k=top_k,
        eps=eps,
        max_tokens=max_tokens,
        cancer_column=cancer_column,
        cancer_label=cancer_label,
        groupby=groupby,
    )
    (root / "variant-evidence.json").write_text(
        json.dumps(candidates, ensure_ascii=False, default=lambda x: x.tolist())
    )
    frame = pd.DataFrame(records).sort_values(
        ["population", "directional_loa", "match"], ascending=[True, False, True], kind="stable"
    )
    if "species" not in frame:
        frame["species"] = species
    frame["rank"] = frame.groupby("population").cumcount() + 1
    return frame.reset_index(drop=True)
