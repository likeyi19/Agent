"""模型任务只组织原生输入、调用与产物。"""

import json
from dataclasses import asdict
import numpy as np

from . import epiagent, epizoo, inference
from .inputs import prepare, labels, encode
from .history import directory
from .training import seed_all
from .weights import model_state, read_json


def _restore(method, state, config, device, *, classes=None, continuous=False, from_backbone=None):
    options = config.get("architecture", config)
    if method == "epizoo":
        return epizoo.load_model(
            state,
            device,
            options,
            classes=classes,
            continuous=continuous,
            from_backbone=from_backbone,
            lora=config.get("lora"),
        )
    if method != "epiagent":
        raise ValueError(f"Unknown model: {method}")
    if classes is not None:
        return epiagent.load_classifier(state, classes, device, from_backbone=from_backbone, config=options)
    return epiagent.load_model(state, device, continuous=continuous, from_backbone=continuous, config=options)


def _infer(
    task,
    adata,
    method,
    weights,
    *,
    model_config,
    species,
    device,
    max_length,
    batch_size,
    seed,
    classes=None,
    label_encoding="ordered",
    rare_threshold="auto",
    embeddings=False,
    out_dir=None,
    features=None,
    top_n=None,
    decoder_ccres=None,
    cancer_column=None,
    cancer_label=None,
    role=None,
    axis_files=None,
    **inputs,
):
    seed_all(seed)
    config = read_json(model_config) or {}
    if method == "epizoox":
        from .epizoox import embed

        return embed(
            adata, weights, config, model_config, role, device, max_length, batch_size, inputs, axis_files
        )
    if task == "classification":
        classes = read_json(classes) if classes is not None else config.get("classes")
        if classes is None:
            raise ValueError("Supply the classifier's ordered labels or its training configuration.")
        if rare_threshold == "auto":
            rare_threshold = 0.005 if method == "epiagent" and label_encoding == "label_encoder" else None
        if label_encoding == "label_encoder":
            classes = sorted(classes)
    continuous = task == "imputation"
    data, sentences = prepare(adata, method, species, continuous=continuous, **inputs)
    if method == "epizoo_cancer":
        model, ids, mapping = epizoo.cancer_model(
            adata, model_state(weights), config, device, cancer_column, cancer_label
        )
        loader = epizoo.cancer_loader(sentences, ids, max_length, batch_size)
        result = inference.embed(adata, model, "epizoo", loader, device)
        result.obs["cancer_type_index"] = ids
        result.uns["cancer_labels"] = sorted(mapping, key=mapping.get)
        return result
    model = _restore(
        method,
        model_state(weights),
        config,
        device,
        classes=classes,
        continuous=continuous,
        from_backbone=False,
    )
    model.eval()
    if continuous:
        return inference.impute(
            adata,
            model,
            method,
            data,
            sentences,
            species,
            max_length,
            batch_size,
            device,
            out_dir,
            features,
            top_n,
            decoder_ccres,
            embeddings,
        )
    loader = inference.inference_loader(method, sentences, species, max_length, batch_size)
    if task == "classification":
        return inference.classify(adata, model, method, loader, device, classes, embeddings, rare_threshold)
    return inference.embed(adata, model, method, loader, device)


def _train(
    task,
    adata,
    method,
    weights,
    steps,
    out_dir,
    *,
    model_config,
    species,
    device,
    max_length,
    batch_size,
    seed,
    learning_rate,
    warmup_steps,
    save_steps,
    log_steps,
    resume_state,
    native_options,
    lora=None,
    scheduler=None,
    label_column=None,
    label_table=None,
    cell_id_column=None,
    validation=None,
    validation_label=None,
    classes=None,
    from_backbone=None,
    cancer_column=None,
    **inputs,
):
    seed_all(seed)

    root = directory(out_dir)
    config = read_json(model_config) or {}
    continuous = task == "imputation"
    data, sentences = prepare(
        adata,
        method,
        species,
        continuous=continuous,
        need_counts=task == "foundation" and method == "epiagent",
        **inputs,
    )
    state = model_state(weights)
    encoded = val = cancer_ids = None
    cancer = method == "epizoo_cancer"
    if task == "classification":
        values = labels(adata, label_column, label_table, cell_id_column)
        if classes is None and not from_backbone:
            classes = config.get("classes")
        if from_backbone is None:
            from_backbone = not any(key.startswith("classifier.") for key in state)
        if classes is None and (from_backbone is False or resume_state is not None):
            raise ValueError("Continue a classifier with its saved class order.")
        if classes is None:
            from_backbone = True
            classes = np.unique(values).tolist()
        else:
            classes = list(read_json(classes))
        encoded = encode(values, classes)
        if validation is not None:
            if method != "epizoo":
                raise ValueError("The native EpiAgent classifier has no validation loader.")
            _, tokens = prepare(validation, method, species, **inputs)
            val = tokens, encode(labels(validation, validation_label or label_column), classes)
    if cancer:
        model, cancer_ids, mapping = epizoo.cancer_model(
            adata, state, config, device, cancer_column, training=True
        )
    else:
        model = _restore(
            method, state, config, device, classes=classes, continuous=continuous, from_backbone=from_backbone
        )
    del state
    parameters = epiagent.training_options(
        native_options,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        save_steps=save_steps,
        log_steps=log_steps,
        scheduler=scheduler,
    )
    if cancer:
        parameters = cancer_defaults(steps, parameters)
    common = dict(
        steps=steps,
        device=device,
        max_length=max_length,
        batch_size=batch_size,
        continuous=continuous,
        parameters=parameters,
    )
    if method in ("epizoo", "epizoo_cancer"):
        if resume_state is not None:
            raise ValueError("EpiZoo continues from weights with a fresh optimizer.")
        architecture = asdict(model.cfg)
        if lora is None and task == "foundation" and not cancer:
            lora = {"use_transformer": True, "use_decoder": True}
        lora = getattr(model, "_agent_native_lora", lora)
    else:
        if lora:
            raise ValueError("The native EpiAgent trainer does not implement LoRA.")
        architecture = epiagent.architecture(model)
    metadata = dict(
        method=method,
        task=task,
        species=species,
        architecture=architecture,
        steps=steps,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        training=parameters,
        device=device,
    )
    if cancer:
        from collections import Counter

        names = sorted(mapping, key=mapping.get)
        metadata.update(
            cancer_column=cancer_column,
            cancer_label_mapping=mapping,
            cancer_label_counts=dict(Counter(names[i] for i in cancer_ids)),
            cca_alpha=parameters.get("cca_alpha", 1),
        )
    if classes is not None:
        metadata["classes"] = classes
        (root / "classes.json").write_text(json.dumps(classes, ensure_ascii=False))
    if lora:
        metadata["lora"] = lora
    if method == "epiagent":
        epiagent.fit(model, data, sentences, encoded, root, resume=resume_state, metadata=metadata, **common)
    else:
        epizoo.fit(
            model,
            data,
            sentences,
            encoded,
            root,
            species=int(species == "mouse"),
            validation=val,
            cancer_ids=cancer_ids,
            metadata=metadata,
            lora=lora,
            **common,
        )


def extract_cell_embeddings(
    adata,
    method,
    weights,
    *,
    species="human",
    frequency=None,
    cell_number=None,
    filter_index=None,
    species_offset=700460,
    vocabulary=None,
    layer=None,
    input_scale="counts",
    sentence_key=None,
    model_config=None,
    batch_size=4,
    max_length=8192,
    device="cuda",
    seed=0,
    cancer_column=None,
    cancer_label=None,
    role=None,
    axis_files=None,
):
    return _infer("embedding", **locals())


def predict_cell_types(
    adata,
    method,
    weights,
    *,
    classes=None,
    label_encoding="ordered",
    rare_threshold="auto",
    embeddings=False,
    species="human",
    frequency=None,
    cell_number=None,
    filter_index=None,
    species_offset=700460,
    vocabulary=None,
    layer=None,
    input_scale="counts",
    sentence_key=None,
    model_config=None,
    batch_size=4,
    max_length=8192,
    device="cuda",
    seed=0,
):
    return _infer("classification", **locals())


def impute_accessibility(
    adata,
    method,
    weights,
    out_dir,
    *,
    features=None,
    top_n=None,
    decoder_ccres=None,
    embeddings=False,
    species="human",
    frequency=None,
    cell_number=None,
    filter_index=None,
    species_offset=700460,
    vocabulary=None,
    layer=None,
    input_scale="counts",
    sentence_key=None,
    model_config=None,
    batch_size=4,
    max_length=8192,
    device="cuda",
    seed=0,
):
    return _infer("imputation", **locals())


def review_defaults(source, params):
    """从实际训练签名或配置类读取包装函数转交给原生包的选项。"""
    from inspect import signature
    from pkgutil import resolve_name

    method = params.get("method")
    defaults = {}
    if isinstance(source, dict):
        if not isinstance(method, str):
            return defaults
        defaults["batch_size"] = default_batch_size(method)
        source = source.get(method)
        if method == "epizoo_cancer":
            # 预热与保存间隔会随用户修改的总步数改变，保留自动值。
            defaults.update(cancer_defaults(None, {}))
    if isinstance(source, str):
        defaults.update({k: p.default for k, p in signature(resolve_name(source)).parameters.items()
                         if p.default is not p.empty})
    options = params.get("native_options")
    if isinstance(options, dict):
        defaults.update(options)
    if "lr" in defaults:
        defaults.setdefault("learning_rate", defaults["lr"])
    return defaults


def cancer_defaults(steps, options):
    values = dict(log_steps=50)
    if steps is not None:
        values.update(warmup_steps=min(steps // 5, 200), save_steps=steps)
    if "learning_rate" not in options:
        values["lr"] = 5e-5
    return values | options


def default_batch_size(method):
    return 4 if method == "epizoo_cancer" else 2


def fine_tune_foundation_model(
    adata,
    method,
    weights,
    steps,
    out_dir,
    *,
    lora=None,
    scheduler=None,
    species="human",
    frequency=None,
    cell_number=None,
    filter_index=None,
    species_offset=700460,
    vocabulary=None,
    layer=None,
    input_scale="counts",
    sentence_key=None,
    model_config=None,
    batch_size=None,
    max_length=8192,
    device="cuda",
    seed=0,
    learning_rate=None,
    warmup_steps=None,
    save_steps=None,
    log_steps=None,
    resume_state=None,
    native_options=None,
    cancer_column=None,
):
    if batch_size is None:
        batch_size = default_batch_size(method)
    return _train("foundation", **locals())


def train_cell_type_classifier(
    adata,
    method,
    weights,
    steps,
    out_dir,
    *,
    label_column,
    label_table=None,
    cell_id_column=None,
    classes=None,
    from_backbone=None,
    validation=None,
    validation_label=None,
    species="human",
    frequency=None,
    cell_number=None,
    filter_index=None,
    species_offset=700460,
    vocabulary=None,
    layer=None,
    input_scale="counts",
    sentence_key=None,
    model_config=None,
    batch_size=2,
    max_length=8192,
    device="cuda",
    seed=0,
    learning_rate=None,
    warmup_steps=None,
    save_steps=None,
    log_steps=None,
    resume_state=None,
    native_options=None,
):
    return _train("classification", **locals())


def train_imputation_model(
    adata,
    method,
    weights,
    steps,
    out_dir,
    *,
    lora=None,
    scheduler=None,
    species="human",
    frequency=None,
    cell_number=None,
    filter_index=None,
    species_offset=700460,
    vocabulary=None,
    layer=None,
    input_scale="counts",
    sentence_key=None,
    model_config=None,
    batch_size=2,
    max_length=8192,
    device="cuda",
    seed=0,
    learning_rate=None,
    warmup_steps=None,
    save_steps=None,
    log_steps=None,
    resume_state=None,
    native_options=None,
):
    return _train("imputation", **locals())


from .osp import train_osp_model, predict_osp_response
from .pt import train_pt_model, predict_pt_response
from .rdi import train_rdi_model, infer_reference_embeddings, infer_query_embeddings
from .knockout import simulate_ccre_knockout, build_cell_state_reference
