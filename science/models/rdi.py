import anndata as ad
import torch
from torch.utils.data import DataLoader

from science.progress import batches as track_batches
from . import epiagent
from .history import directory
from .inputs import encode, matching_data, read_pairs, signals
from .training import seed_all
from .weights import human_config, model_state, read_json


def load_model(checkpoint, config, device, *, from_backbone):
    from epiagent.model import EpiAgent_BC

    state = model_state(checkpoint)
    if from_backbone is None:
        from_backbone = "batch_embedding.weight" not in state
    if from_backbone:
        if not config or "batch_num" not in config:
            raise ValueError("Supply batch_num for the new batch embedding.")
        state["criterion_CCA.pos_weight"] = torch.tensor(1.0)
    options = human_config(state, config)
    options["batch_num"] = (
        config["batch_num"] if config and "batch_num" in config else state["batch_embedding.weight"].shape[0]
    )
    with torch.device("meta"):
        model = EpiAgent_BC(**options, pos_weight_signals=state.get("criterion_SR.pos_weight"))
    if from_backbone:
        model.batch_embedding.to_empty(device="cpu")
        model.batch_embedding.reset_parameters()
        state["batch_embedding.weight"] = model.batch_embedding.weight.detach()
    model.load_state_dict(state, assign=True)
    return model.to(device)


def train_rdi_model(
    adata,
    weights,
    batch_label,
    steps,
    out_dir,
    *,
    batches=None,
    matched=None,
    matching=None,
    classifier_weights=None,
    learning_rate=5e-4,
    classifier_learning_rate=1e-5,
    weight_decay=0.01,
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
    from epiagent.dataset import CellDatasetForRDI, collate_fn_for_RDI
    from epiagent.train import fine_tune_epiagent_for_RDI
    from epiagent.utils import _rdi_batch_encoder, generate_adata_for_RDI

    seed_all(seed)
    root = directory(out_dir)
    config = read_json(model_config) or {}
    if batches is None:
        batches = config.get("batches")
    if batches is None:
        batches = _rdi_batch_encoder(adata.obs[batch_label]).classes_.tolist()
    index = {v: i for i, v in enumerate(batches)}
    settings = dict(config.get("architecture", config), batch_num=len(batches))
    model = load_model(weights, settings, device, from_backbone=None)
    if matched is None:
        data, sentences = signals(adata, frequency, vocabulary, layer, input_scale, sentence_key)
        matching_data(data, adata.obs, [batch_label], sentences)
        if matching is not None:
            # 训练目标沿原始细胞行，输入序列及批次来自配对细胞。保持原始训练行顺序。
            rows = read_pairs(matching).copy()
            if "training_row" in rows:
                rows = rows.set_index("training_row")
            original = rows["original_cell_id"]
            source = rows["matched_cell_id"].where(rows["source"] == "simulated data", original)
            matched = data[original.tolist(), :].copy()
            rows["predicted_cell_sentences"] = matched.obs["cell_sentences"].to_numpy()
            rows[["cell_sentences", batch_label]] = data.obs.loc[
                source, ["cell_sentences", batch_label]
            ].to_numpy()
            matched.obs = rows
        else:
            initial = (
                adata.obsm[embedding_key]
                if embedding_key
                else epiagent.embed(model, sentences, device, max_length, batch_size)
            )
            data.obsm["X_epiagent_initial"] = initial
            matched = generate_adata_for_RDI(
                data, "X_epiagent_initial", batch_label, ot_max_iterations, _batch_index=index
            )
        del data
    rows = matched.obs
    fields = [
        "source",
        "original_cell_id",
        "original_batch",
        "matched_cell_id",
        "batch_pair",
        "matching_distance",
        batch_label,
    ]
    rows[fields].to_csv(root / "matching.csv", index_label="training_row")
    dataset = CellDatasetForRDI(
        matched,
        rows.cell_sentences,
        rows.predicted_cell_sentences,
        max_length=max_length,
        alpha_for_CCA=1,
        is_random=True,
        num_cCRE=matched.n_vars,
        batch_ids=[index[v] for v in rows[batch_label]],
    )
    options = epiagent.training_options(
        native_options,
        learning_rate=learning_rate,
        log_steps=log_steps,
        save_steps=save_steps,
        warmup_steps=warmup_steps,
        classifier_learning_rate=classifier_learning_rate,
        weight_decay=weight_decay,
    )
    epiagent.fit_task(
        fine_tune_epiagent_for_RDI,
        model,
        dataset,
        collate_fn_for_RDI,
        root,
        options,
        resume_state,
        task="rdi",
        steps=steps,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        device=device,
        num_classes=len(batches),
        classifier_weights=classifier_weights,
        batch_label=batch_label,
        batches=batches,
        ot_max_iterations=ot_max_iterations,
    )


def infer_reference_embeddings(
    adata,
    weights,
    *,
    batch_label=None,
    batches=None,
    key_added="X_epiagent_rdi",
    unconditioned_key=None,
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
    from epiagent.dataset import TestCellDatasetForRDI, collate_fn_for_RDI_test
    from epiagent.inference import infer_cell_embeddings_for_RDI

    seed_all(seed)
    config = read_json(model_config) or {}
    if batches is None:
        batches = config["batches"]
    column = batch_label or config["batch_label"]
    ids = encode(adata.obs[column], batches)
    _, sentences = signals(adata, frequency, vocabulary, layer, input_scale, sentence_key, sequence_only=True)
    model = load_model(weights, config.get("architecture", config), device, from_backbone=False)
    test = TestCellDatasetForRDI(sentences, max_length=max_length, is_random=True, batch_ids=ids.tolist())
    loader = DataLoader(test, batch_size=batch_size, collate_fn=collate_fn_for_RDI_test)
    out = ad.AnnData(obs=adata.obs.copy())
    out.obsm[key_added] = infer_cell_embeddings_for_RDI(model, device, track_batches(loader))
    if unconditioned_key:
        out.obsm[unconditioned_key] = epiagent.embed(model, sentences, device, max_length, batch_size)
    return out


def infer_query_embeddings(
    adata,
    weights,
    *,
    key_added="X_epiagent_rdi",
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
    seed_all(seed)
    config = read_json(model_config) or {}
    _, sentences = signals(adata, frequency, vocabulary, layer, input_scale, sentence_key, sequence_only=True)
    model = load_model(weights, config.get("architecture", config), device, from_backbone=False)
    out = ad.AnnData(obs=adata.obs.copy())
    out.obsm[key_added] = epiagent.embed(model, sentences, device, max_length, batch_size, progress=True)
    return out
