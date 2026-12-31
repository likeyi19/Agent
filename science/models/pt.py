import gzip
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
from science.data.targets import gene_names

from science.progress import batches
from . import epiagent
from .history import directory
from .inference import feature_indices, inference_loader, write_batch
from .inputs import prediction_inputs, read_pairs, signals
from .training import seed_all
from .weights import human_config, model_state, read_json


def load_model(checkpoint, graph, width, device, *, from_backbone, config=None):
    from epiagent.model import EpiAgent_PT

    state = model_state(checkpoint)
    options = human_config(state, config)
    if from_backbone:
        options["pos_weight_for_CCA"] = torch.tensor(1.0)
    else:
        from .weights import layer_count

        options["num_layers_GNN"] = (config or {}).get("num_layers_GNN", layer_count(state, "sim_layers."))
    edges = (
        torch.as_tensor(graph["edge_index"], dtype=torch.long)
        if "edge_index" in graph
        else state["edge_index"]
    )
    weights = (
        torch.as_tensor(graph["edge_weight"], dtype=torch.float32)
        if "edge_weight" in graph
        else state["edge_weight"]
    )
    with torch.device("meta"):
        model = EpiAgent_PT(
            **options,
            gene_count=len(graph["genes"]),
            decoder_features=width,
            edge_index=edges,
            edge_weight=weights,
        )
    if from_backbone:
        if "perturbation_embedding.weight" in state:
            raise ValueError("Provide the original PT graph and gene order in model_config.")
        state.pop("criterion_SR.pos_weight", None)
        for layer in ("signal_decoder", "perturbation_embedding", "sim_layers", "layer_norm_for_GCN"):
            module = getattr(model, layer).to_empty(device="cpu")
            if isinstance(module, torch.nn.ModuleList):
                for submodule in module:
                    submodule.reset_parameters()
            else:
                module.reset_parameters()
            state.update({layer + "." + key: value for key, value in module.state_dict().items()})
        state.update(edge_index=edges, edge_weight=weights)
        state["criterion_CCA.pos_weight"] = options["pos_weight_for_CCA"]
    elif (
        edges is not state["edge_index"]
        and not torch.equal(state["edge_index"], edges)
        or weights is not state["edge_weight"]
        and not torch.equal(state["edge_weight"], weights)
    ):
        raise ValueError("Checkpoint topology differs from the accepted panel graph")
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device)


def panel(observed, config, hgnc, go):
    from epiagent.utils import perturbation_go_graph

    names, ids = gene_names(observed, hgnc)
    if "graph" in config:
        graph = config["graph"]
        if not set(names.values()).issubset(graph["genes"]):
            raise ValueError("PT continuation uses the existing gene panel.")
        return names, graph
    genes = sorted(set(names.values()))
    with (gzip.open if str(go).endswith(".gz") else open)(go, "rt") as stream:
        mapping = json.load(stream)
    edges, weights = perturbation_go_graph([set(mapping[s]) for s in genes])
    return names, dict(genes=genes, hgnc=ids, edge_index=edges, edge_weight=weights)


def decoder_axis(data, decoder, features=None, top_n=None):
    if decoder is not None:
        table = decoder if isinstance(decoder, pd.DataFrame) else pd.read_csv(decoder, sep="\t")
        features = table.ccre
    return feature_indices(data, features, top_n)


def match(data, zero, labels, targets, context_column, control, supervised, budget):
    from epiagent.utils import match_control_cells

    contexts = data.obs[context_column] if context_column else pd.Series("all", index=data.obs_names)
    evidence = []
    for group in pd.unique(contexts):
        group_mask = contexts.isna() if pd.isna(group) else contexts.eq(group)
        controls = np.flatnonzero((group_mask & labels.eq(control)).fillna(False))
        for gene in supervised:
            measured = np.flatnonzero((group_mask & targets.eq(gene)).fillna(False))
            if not len(measured):
                continue
            if not len(controls):
                raise ValueError(f"No controls for {group}")
            matched, distance, mass = match_control_cells(zero, controls, measured, budget)
            evidence.extend(
                zip(
                    data.obs_names[controls],
                    data.obs_names[matched],
                    [gene] * len(matched),
                    [group] * len(matched),
                    distance,
                    mass,
                )
            )
    return pd.DataFrame(
        evidence,
        columns=["source_cell", "target_cell", "target_gene", "context", "cosine_distance", "transport_mass"],
    )


def train_pt_model(
    adata,
    weights,
    condition_column,
    control_label,
    steps,
    out_dir,
    *,
    go=None,
    hgnc=None,
    supervised=None,
    held_out=None,
    context_column=None,
    decoder=None,
    features=None,
    top_n=None,
    matching=None,
    learning_rate=None,
    embedding_key=None,
    ot_max_iterations=2_000_000,
    save_steps=None,
    log_steps=None,
    warmup_steps=None,
    native_options=None,
    resume_state=None,
    frequency=None,
    vocabulary=None,
    layer=None,
    input_scale="counts",
    sentence_key=None,
    model_config=None,
    device="cuda",
    batch_size=8,
    max_length=8192,
    seed=0,
):
    from epiagent.dataset import TrainCellDatasetForPT, collate_fn_for_PT_train
    from epiagent.train import fine_tune_epiagent_for_UFE

    seed_all(seed)
    root = directory(out_dir)
    config = read_json(model_config) or {}
    labels = adata.obs[condition_column]
    observed = labels[labels.notna() & labels.ne(control_label)].unique()
    names, graph = panel(observed, config, hgnc, go)
    genes = graph["genes"]
    panel_genes = set(genes)
    if held_out is not None:
        held_out = [names.get(g, g) for g in held_out]
        if not set(held_out) <= panel_genes:
            raise ValueError("Held-out genes must be part of the panel.")
    if supervised is None:
        supervised = config.get("supervised", [g for g in genes if g not in (held_out or [])])
    supervised = [names.get(g, g) for g in supervised]
    selected = set(supervised)
    if held_out is not None and set(held_out) != panel_genes - selected:
        raise ValueError("Supervised and held-out genes must partition the panel.")
    if not selected <= panel_genes or selected != set(config.get("supervised", supervised)):
        raise ValueError("Use the supervised gene identities of the PT panel.")
    held_out = [g for g in genes if g not in selected]
    eligible = (
        (labels.eq(control_label) | labels.map(names).isin(supervised)).fillna(False).to_numpy(dtype=bool)
    )
    data = adata[eligible]
    tfidf, sentences = signals(data, frequency, vocabulary, layer, input_scale, sentence_key)
    axis = decoder_axis(tfidf, decoder, features, top_n)
    pd.DataFrame(dict(canonical_index=axis, ccre=tfidf.var_names[axis])).to_csv(
        root / "decoder.tsv.gz", sep="\t", index=False
    )
    model = load_model(
        weights,
        graph,
        len(axis),
        device,
        from_backbone="graph" not in config,
        config=config.get("architecture", config),
    )
    labels = data.obs[condition_column]
    if matching is None:
        zero = (
            data.obsm[embedding_key]
            if embedding_key
            else epiagent.embed(model, sentences, device, max_length, batch_size)
        )
        matching = match(
            data,
            zero,
            labels,
            labels.map(names),
            context_column,
            control_label,
            supervised,
            ot_max_iterations,
        )
    else:
        matching = read_pairs(matching)
    matching.to_csv(root / "matching.csv", index=False)
    positions = pd.Series(np.arange(data.n_obs), index=data.obs_names)
    indices = {v: i for i, v in enumerate(genes)}
    examples = [(i, i, -1) for i in range(data.n_obs)]
    examples.extend(
        (positions[s], positions[t], indices[g])
        for s, t, g in zip(matching.source_cell, matching.target_cell, matching.target_gene)
    )
    dataset = TrainCellDatasetForPT(tfidf.X, sentences, examples, axis, max_length=max_length, is_random=True)
    options = epiagent.training_options(
        native_options,
        learning_rate=learning_rate,
        log_steps=log_steps,
        save_steps=save_steps,
        warmup_steps=warmup_steps,
    )
    epiagent.fit_task(
        fine_tune_epiagent_for_UFE,
        model,
        dataset,
        collate_fn_for_PT_train,
        root,
        options,
        resume_state,
        task="pt",
        steps=steps,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        device=device,
        graph=graph,
        decoder_features=len(axis),
        supervised=supervised,
        held_out=held_out,
        control_label=control_label,
        condition_column=condition_column,
        context_column=context_column,
        ot_max_iterations=ot_max_iterations,
    )


def predict_pt_response(
    adata,
    weights,
    target_genes,
    out_dir,
    *,
    model_config,
    decoder=None,
    condition_column=None,
    control_label=None,
    hgnc=None,
    frequency=None,
    vocabulary=None,
    layer=None,
    input_scale="counts",
    sentence_key=None,
    device="cuda",
    batch_size=8,
    max_length=8192,
    seed=0,
):
    seed_all(seed)
    config = read_json(model_config) or {}
    graph = config["graph"]
    symbols = gene_names(target_genes, hgnc)[0]
    requested = list(dict.fromkeys(symbols[g] for g in target_genes))
    if condition_column:
        adata = adata[
            adata.obs[condition_column]
            == (config["control_label"] if control_label is None else control_label)
        ]
    tfidf, sentences = prediction_inputs(adata, frequency, vocabulary, layer, input_scale, sentence_key)
    axis = decoder_axis(tfidf, decoder)
    model = load_model(
        weights, graph, len(axis), device, from_backbone=False, config=config.get("architecture", config)
    ).eval()
    baseline = epiagent.embed(model, sentences, device, max_length, batch_size)
    obs = pd.concat([adata.obs] * len(requested))
    obs["query_cell_id"] = obs.index
    obs["target_gene"] = np.repeat(requested, adata.n_obs)
    if graph.get("hgnc"):
        obs["target_hgnc_id"] = obs.target_gene.map(graph["hgnc"])
    if "supervised" in config:
        obs["training_role"] = np.where(obs.target_gene.isin(config["supervised"]), "supervised", "held_out")
    obs.index = [f"{g}:{cell}" for g in requested for cell in adata.obs_names]
    output = ad.AnnData(
        obs=obs,
        var=tfidf.var.iloc[axis].copy(),
        uns=dict(
            matrix_semantics="pt_predicted_tfidf",
            control_label=control_label or config.get("control_label", "control"),
        ),
    )
    path = Path(out_dir) / "predicted.h5ad"
    output.write_h5ad(path)
    loader = inference_loader("epiagent", sentences, "human", max_length, batch_size)
    kind = torch.device(device).type
    with (
        torch.inference_mode(),
        torch.autocast(device_type=kind, enabled=kind == "cuda"),
        h5py.File(path, "r+") as h,
    ):
        genes = model.gene_representations()
        start = 0
        for gene in batches(requested):
            condition = genes[graph["genes"].index(gene)]
            offset = 0
            for batch in loader:
                result = model(
                    batch.to(device),
                    cls_condition_cached=condition.expand(len(batch), -1),
                    return_SD_output=True,
                )
                write_batch(
                    h,
                    len(obs),
                    start,
                    {
                        "X": result["predicted_signals"].float().cpu().numpy(),
                        "obsm/X_epiagent_pt": result["transformer_outputs"][:, 0].float().cpu().numpy(),
                        "obsm/X_epiagent_control": baseline[offset : offset + len(batch)],
                    },
                )
                offset += len(batch)
                start += len(batch)
