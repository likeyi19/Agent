"""EpiAgent 原生模型及 UFE、SCA、DI 数据集。"""

import torch
from torch.utils.data import DataLoader

from science.progress import batches
from .training import run_native
from .weights import human_config, model_state


def architecture(model):
    """Record the effective constructor settings, including choices invisible in tensor shapes."""
    cfg = model.config
    return dict(
        vocab_size=cfg.vocab_size,
        num_layers=cfg.num_hidden_layers,
        embedding_dim=cfg.hidden_size,
        num_attention_heads=cfg.num_attention_heads,
        max_rank_embeddings=cfg.max_position_embeddings,
        use_flash_attn=cfg.use_flash_attn,
    )


def load_model(state, device, *, continuous=False, from_backbone=False, config=None):
    from epiagent.model import EpiAgent

    if continuous and from_backbone:
        state.pop("criterion_SR.pos_weight", None)
    options = human_config(state, config)
    if "signal_decoder.weight" in state:
        options["decoder_features"] = (config or {}).get(
            "decoder_features", state["signal_decoder.weight"].shape[0]
        )
    with torch.device("meta"):
        model = EpiAgent(**options, pos_weight_signals=state.get("criterion_SR.pos_weight"))
    if continuous:
        model.criterion_SR = torch.nn.MSELoss()
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device)


def load_classifier(state, classes, device, *, from_backbone=False, config=None):
    """Restore an exact classifier or initialize its shared encoder from UFE weights."""
    from epiagent.model import EpiAgent_supervised, classifier

    if from_backbone:
        state = {
            k: v
            for k, v in state.items()
            if k.startswith(("cCRE_embedding.", "rank_embedding.", "EpiAgent_transformer."))
        }
    options = human_config(state, config, supervised=True)
    with torch.device("meta"):
        model = EpiAgent_supervised(num_classes=len(classes), **options)
    if from_backbone:
        # Only the classifier is new. Strict loading checks every shared tensor.
        model.classifier = classifier(model.config.hidden_size, len(classes))
        state.update(("classifier." + k, v) for k, v in model.classifier.state_dict().items())
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device)


def fit(
    model,
    data,
    sentences,
    encoded,
    root,
    *,
    steps,
    device,
    batch_size,
    max_length,
    continuous,
    resume,
    metadata,
    parameters,
):
    from epiagent import dataset as ds
    from epiagent.train import fine_tune_epiagent_for_SCA, fine_tune_epiagent_for_UFE

    if encoded is not None:
        dataset = ds.CellDatasetForSCA(sentences, encoded, max_length=max_length, is_random=True)
        train, collate = fine_tune_epiagent_for_SCA, ds.collate_fn_for_SCA
    else:
        train = fine_tune_epiagent_for_UFE
        if continuous:
            factory, collate = ds.CellDatasetForDI, ds.collate_fn_for_DI
            parameters.setdefault("scheduler", "NoamLR")
        else:
            factory, collate = ds.CellDatasetForUFE, ds.collate_fn_for_UFE
        dataset = factory(
            data, sentences, num_cCRE=data.n_vars, max_length=max_length, alpha_for_CCA=1, is_random=True
        )
        model.criterion_CCA.pos_weight = torch.tensor(1.0, device=device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    run_native(train, model, loader, root, metadata, parameters, resume=resume)


def embed(model, sentences, device, max_length, batch_size, *, progress=False):
    from epiagent.inference import infer_cell_embeddings

    from .inference import inference_loader

    loader = inference_loader("epiagent", sentences, "human", max_length, batch_size)
    return infer_cell_embeddings(model, device, batches(loader) if progress else loader)


def training_options(native_options, **values):
    return dict(native_options or {}) | {k: v for k, v in values.items() if v is not None}


def fit_task(
    train,
    model,
    dataset,
    collate,
    root,
    options,
    resume_state,
    *,
    task,
    steps,
    batch_size,
    max_length,
    seed,
    device,
    classifier_weights=None,
    num_classes=None,
    **details,
):
    from pathlib import Path

    head = None
    if num_classes is not None:
        from epiagent.model import classifier

        head = classifier(model.config.hidden_size, num_classes)
        if resume_state and classifier_weights is None:
            stem = Path(resume_state).stem
            classifier_weights = Path(resume_state).with_name(
                "classifier.pth" if stem == "model" else stem + "_classifier.pth"
            )
        if classifier_weights:
            head.load_state_dict(model_state(classifier_weights))
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate, shuffle=True)
    metadata = dict(
        method="epiagent",
        task=task,
        steps=steps,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        seed=seed,
        architecture=architecture(model),
        is_random=True,
        **details,
    )
    run_native(train, model, loader, root, metadata, options, resume=resume_state, classifier=head)
