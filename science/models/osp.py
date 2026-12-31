from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from science.progress import batches
from . import epiagent
from .history import directory
from .inference import write_batch
from .inputs import matching_data, prediction_inputs, read_pairs, signals
from .training import seed_all
from .weights import human_config, model_state, read_json


def load_model(checkpoint, config, device, *, from_backbone):
    from epiagent.model import EpiAgent_OSP

    state = model_state(checkpoint)
    if from_backbone is None:
        from_backbone = "per_embedding.weight" not in state
    options = human_config(state, config)
    with torch.device("meta"):
        model = EpiAgent_OSP(**options)
    if from_backbone:
        state.pop("criterion_SR.pos_weight", None)
        model.per_embedding.to_empty(device="cpu")
        model.per_embedding.reset_parameters()
        state["per_embedding.weight"] = model.per_embedding.weight.detach()
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device)


def train_osp_model(
    adata,
    weights,
    condition_column,
    steps,
    out_dir,
    *,
    resting_label="resting",
    stimulated_label="stimulated",
    cell_type_column=None,
    matching=None,
    classifier_weights=None,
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
    from epiagent.dataset import CellDatasetForOSP, collate_fn_for_OSP
    from epiagent.train import fine_tune_epiagent_for_OSP
    from epiagent.utils import generate_adata_for_OSP

    seed_all(seed)
    root = directory(out_dir)
    config = read_json(model_config) or {}
    model = load_model(weights, config.get("architecture", config), device, from_backbone=None)
    labels = [resting_label, stimulated_label]
    data = adata[adata.obs[condition_column].isin(labels)]
    tfidf, sentences = signals(data, frequency, vocabulary, layer, input_scale, sentence_key)
    fields = [condition_column] + ([cell_type_column] if cell_type_column else [])
    zero = data.obsm[embedding_key] if embedding_key else None
    if matching is None and zero is None:
        zero = epiagent.embed(model, sentences, device, max_length, batch_size)
    matching_data(tfidf, data.obs, fields, sentences)
    if zero is not None:
        tfidf.obsm["cell_embeddings_zero_shot"] = zero
    if matching is None:
        pairs = None
    else:
        table = read_pairs(matching).set_index("original_cell_id")

        def pairs(resting, stimulated):
            selected = table.loc[data.obs_names[resting]]
            targets = data.obs_names.get_indexer(selected.matched_cell_id)
            if not np.isin(targets, stimulated).all():
                raise ValueError("Matched cells must belong to the corresponding stimulated population.")
            return targets, selected.matching_distance.to_numpy(), selected.transport_mass.to_numpy()

    matched = generate_adata_for_OSP(
        tfidf,
        perturbation_label=condition_column,
        pre_label=resting_label,
        post_label=stimulated_label,
        cell_type_label=cell_type_column,
        ot_max_iterations=ot_max_iterations,
        _pairs=pairs,
    )
    rows = matched.obs
    fields = [
        "original_cell_id",
        "matched_cell_id",
        "original_condition",
        "target_condition",
        "matching_distance",
        "transport_mass",
    ]
    if cell_type_column:
        fields.append(cell_type_column)
    rows.loc[rows.per_enabled, fields].to_csv(root / "matching.csv", index=False)
    dataset = CellDatasetForOSP(
        matched,
        rows.cell_sentences,
        rows.predicted_cell_indices,
        rows[condition_column],
        rows.label_for_classification,
        labels,
        num_cCRE=matched.n_vars,
        max_length=max_length,
        is_random=True,
    )
    options = epiagent.training_options(
        native_options,
        learning_rate=learning_rate,
        log_steps=log_steps,
        save_steps=save_steps,
        warmup_steps=warmup_steps,
    )
    epiagent.fit_task(
        fine_tune_epiagent_for_OSP,
        model,
        dataset,
        collate_fn_for_OSP,
        root,
        options,
        resume_state,
        task="osp",
        steps=steps,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        device=device,
        num_classes=2,
        classifier_weights=classifier_weights,
        condition_column=condition_column,
        resting_label=resting_label,
        stimulated_label=stimulated_label,
        cell_type_column=cell_type_column,
        ot_max_iterations=ot_max_iterations,
        reference_cell_types=(
            data.obs[cell_type_column].dropna().astype(str).unique().tolist() if cell_type_column else []
        ),
    )


def predict_osp_response(
    adata,
    weights,
    out_dir,
    *,
    condition_column=None,
    resting_label=None,
    stimulated_label=None,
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
    from epiagent.dataset import TestCellDatasetForOSP, collate_fn_for_OSP_test
    from epiagent.inference import infer_reconstructed_signals

    seed_all(seed)
    config = read_json(model_config) or {}
    labels = [
        resting_label or config.get("resting_label", "resting"),
        stimulated_label or config.get("stimulated_label", "stimulated"),
    ]
    query = adata if condition_column is None else adata[adata.obs[condition_column] == labels[0]]
    tfidf, sentences = prediction_inputs(query, frequency, vocabulary, layer, input_scale, sentence_key)
    model = load_model(weights, config.get("architecture", config), device, from_backbone=False).eval()
    output = ad.AnnData(
        obs=query.obs.copy(),
        var=tfidf.var.copy(),
        uns=dict(
            matrix_semantics="osp_predicted_tfidf",
            resting_label=labels[0],
            stimulated_label=labels[1],
            reference_cell_types=config.get("reference_cell_types", []),
        ),
    )
    output.obsm["X_epiagent_resting"] = epiagent.embed(model, sentences, device, max_length, batch_size)
    path = Path(out_dir) / "predicted.h5ad"
    output.write_h5ad(path)
    with h5py.File(path, "r+") as h:
        for start in batches(range(0, len(sentences), batch_size)):
            batch = sentences[start : start + batch_size]
            ds = TestCellDatasetForOSP(
                batch, perturbation_labels=labels, max_length=max_length, is_random=True
            )
            loader = DataLoader(ds, batch_size=batch_size, collate_fn=collate_fn_for_OSP_test)
            result = infer_reconstructed_signals(model, device, loader, need_cell_embeddings=True)
            write_batch(
                h,
                len(sentences),
                start,
                {"X": result["predicted_signals"], "obsm/X_epiagent_osp": result["cell_embeddings"]},
            )
