"""EpiZoo 从原生权重恢复模型并调用对应任务的训练器。"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .weights import native_config, zoo_config


def _apply_lora(model, state, lora):
    from epizoo.models.lora import apply_lora_to_decoder, apply_lora_to_embedding, apply_lora_to_transformer
    from epizoo.train.finetune import LoRAConfig

    if not isinstance(lora, LoRAConfig):
        inferred = {}
        for key, tensor in state.items():
            if key.endswith(".lora_A"):
                group = {"encoder": "transformer", "signal_decoder": "decoder"}.get(
                    key.split(".")[0], "embedding"
                )
                inferred["use_" + group] = True
                inferred["r"] = tensor.shape[1 if group == "embedding" else 0]
        if not inferred and not lora:
            return
        lora = LoRAConfig(**(inferred | (lora or {})))
    options = dict(r=lora.r, alpha=lora.alpha, dropout=lora.dropout)
    if lora.use_embedding:
        apply_lora_to_embedding(model, **options)
    if lora.use_transformer:
        model.encoder = apply_lora_to_transformer(model.encoder, **options)
    if lora.use_decoder:
        model.signal_decoder = apply_lora_to_decoder(model.signal_decoder, **options)
        _expose_decoder_dimensions(model)
    model._agent_native_lora = vars(lora)


def _expose_decoder_dimensions(model):
    from epizoo.models.lora import LoRALinear

    # Native compute_signal_loss reads this public Linear dimension after wrapping.
    for decoder in model.signal_decoder.decoders.values():
        if isinstance(decoder, LoRALinear):
            decoder.out_features = decoder.linear.out_features


def load_model(
    state, device, config, *, classes=None, from_backbone=False, continuous=False, lora=None, cancer_types=None
):
    from epizoo.models.epizoo import EpiZoo, EpiZooConfig, init_weights
    from epizoo.models.epizoo_anno import EpiZooAnno, EpiZooAnnoConfig
    from epizoo.models.epizoo_di import EpiZooDI

    if cancer_types is not None:
        from epizoo.models.epizoo_cancer import EpiZooCancer, EpiZooCancerConfig

        factory = EpiZooCancer
        cfg = native_config(EpiZooCancerConfig, dict(zoo_config(state, config), num_cancer_types=cancer_types))
    elif classes is not None:
        if from_backbone:
            state = {
                k: v
                for k, v in state.items()
                if k.startswith(("ccre_emb.", "seq_emb.", "rank_emb.", "encoder."))
            }
        if lora:
            lora = dict(lora, use_decoder=False)
        cfg = native_config(EpiZooAnnoConfig, dict(zoo_config(state, config), num_classes=len(classes)))
        factory = EpiZooAnno
    else:
        if continuous:
            state.pop("signal_loss_fn.pos_weight", None)
        cfg = native_config(EpiZooConfig, zoo_config(state, config))
        factory = EpiZooDI if continuous else EpiZoo
    if classes is None:
        for key in ("cca",) if continuous else ("cca", "signal"):
            value = getattr(cfg, key + "_pos_weight")
            if value is not None:
                state.setdefault(key + "_loss_fn.pos_weight", torch.tensor(float(value)))
    with torch.device("meta"):
        model = factory(cfg)
        _apply_lora(model, state, lora)
    if cancer_types is not None and "cancer_emb.weight" not in state:
        if not from_backbone:
            raise ValueError("Inference requires trained cancer embeddings.")
        model.cancer_emb.to_empty(device="cpu")
        model.cancer_emb.reset_parameters()
        state["cancer_emb.weight"] = model.cancer_emb.weight.detach()
    if classes is not None and from_backbone:
        model.classifier.to_empty(device="cpu")
        model.classifier.apply(lambda module: init_weights(module, cfg.init_range))
        state.update(("classifier." + k, v) for k, v in model.classifier.state_dict().items())
    model.load_state_dict(state, assign=True)
    return model.float().to(device) if cancer_types is not None else model.to(device)


def make_trainer(trainer_class, model, loader, config, lora):
    from epizoo.train.finetune import LoRAConfig

    # 已存在的 LoRA 层由 load_model 恢复，不能重复包裹。
    adapter = LoRAConfig(**(lora or {})) if not hasattr(model, "_agent_native_lora") else LoRAConfig()
    trainer = trainer_class(model, loader, config, adapter)
    _expose_decoder_dimensions(trainer.model)
    return trainer, adapter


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
    species,
    validation,
    metadata,
    lora,
    parameters,
    cancer_ids=None,
):
    from dataclasses import asdict

    from epizoo.data.datasets import CellDataset, CellDatasetAnno, CellDatasetDI, collate_fn, collate_fn_anno
    from epizoo.train.annotation import AnnotationTrainConfig, EpiZooAnnotationTrainer
    from epizoo.train.finetune import EpiZooFinetuneTrainer, FineTuneConfig

    if "learning_rate" in parameters:
        parameters["lr"] = parameters.pop("learning_rate")
    parameters.update(output_dir=str(root), device=device, max_steps=steps, log_file=None)
    # 默认保留用户所要求的全部周期权重。
    parameters.setdefault("keep_last", steps)
    options = dict(max_length=max_length, random_sample=True)
    if encoded is not None:
        dataset = CellDatasetAnno(sentences, encoded, **options)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_anno)
        val_loader = None
        if validation is not None:
            val_loader = DataLoader(
                CellDatasetAnno(*validation, **options), batch_size=batch_size, collate_fn=collate_fn_anno
            )
        trainer = EpiZooAnnotationTrainer(
            model, loader, val_loader=val_loader, cfg=AnnotationTrainConfig(**parameters)
        )
    else:
        options.update(human_num_ccres=model.cfg.human_vocab_size, mouse_num_ccres=model.cfg.mouse_vocab_size)
        trainer_class, config_class, collate = EpiZooFinetuneTrainer, FineTuneConfig, collate_fn
        if cancer_ids is not None:
            from epizoo.data.datasets import CellDatasetCancer, collate_fn_cancer
            from epizoo.train.cancer import EpiZooCancerTrainer, CancerTrainConfig

            dataset = CellDatasetCancer(
                sentences,
                [species] * len(sentences),
                cancer_ids,
                cca_alpha=parameters.pop("cca_alpha", 1),
                **options,
            )
            trainer_class, config_class, collate = EpiZooCancerTrainer, CancerTrainConfig, collate_fn_cancer
        elif continuous:
            dataset = CellDatasetDI(data, sentences, species, **options)
        else:
            dataset = CellDataset(sentences, [species] * len(sentences), **options)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
        parameters.setdefault("mode", "sr_cca")
        config = config_class(**parameters)
        trainer, adapter = make_trainer(trainer_class, model, loader, config, lora)
    for group in trainer.optimizer.param_groups:
        group.update(foreach=False, fused=trainer.device.type == "cuda")
    metadata["training"] = asdict(trainer.cfg)
    metadata["training"].update(output_dir=".", log_file="training.csv")
    if encoded is None and not hasattr(model, "_agent_native_lora"):
        metadata["lora"] = asdict(adapter)
    train_and_save(trainer, root, metadata)


def train_and_save(trainer, root, metadata):
    """共用训练进度和最终权重。原生训练器决定测量窗口与优化器步数。"""
    from .history import History
    from .training import save

    if trainer.optimizer is not None and not hasattr(trainer, "optimizer_updates"):
        trainer.optimizer_updates = 0

        def update(*_):
            trainer.optimizer_updates += 1

        trainer.optimizer.register_step_post_hook(update)
    history = History(root, metadata)
    with history.observe(trainer):
        trainer.train()
        history.publish(
            phase="saving_checkpoint",
            executed_iterations=trainer.global_step,
            optimizer_updates=trainer.optimizer_updates,
            amp_skipped_updates=trainer.global_step - trainer.optimizer_updates,
        )
        if hasattr(trainer.cfg, "save_epochs"):
            epoch, remainder = divmod(trainer.global_step, len(trainer.train_loader))
            checkpoint = Path(trainer.cfg.output_dir) / f"epoch_{epoch}.pth" if not remainder else None
        else:
            checkpoint = (
                Path(trainer.recent_ckpts[-1])
                if trainer.recent_ckpts and trainer.global_step % trainer.cfg.save_steps == 0
                else None
            )
        if checkpoint is not None and checkpoint.exists():
            checkpoint.replace(root / "model.pth")
        else:
            save(trainer.model.state_dict(), root / "model.pth")
    return history.summary


def cancer_context(adata, column, label, config, *, initialize=False):
    from epizoo.data.datasets import encode_cancer_labels
    from .inputs import labels

    mapping = config.get("cancer_label_mapping")
    if not initialize and not mapping:
        raise ValueError("Supply the trained cancer_label_mapping with the model configuration.")
    if label is None:
        column = column or config.get("cancer_column")
        if column is None:
            raise ValueError("Specify the observed cancer column or a trained label for inference.")
    values = [label] * adata.n_obs if label is not None else labels(adata, column).tolist()
    return encode_cancer_labels(values, mapping)


def cancer_model(adata, state, config, device, column, label=None, *, training=False):
    ids, mapping = cancer_context(
        adata, column, label, config, initialize=training and "cancer_emb.weight" not in state
    )
    model = load_model(
        state,
        device,
        config.get("architecture", config),
        cancer_types=len(mapping),
        lora=config.get("lora"),
        from_backbone=training,
    )
    return model, ids, mapping


def cancer_loader(sentences, ids, max_length, batch_size):
    from epizoo.data.datasets import InferenceCellDatasetCancer, inference_collate_fn_cancer

    data = InferenceCellDatasetCancer(sentences, [0] * len(ids), ids, max_length=max_length)
    return DataLoader(data, batch_size=batch_size, collate_fn=inference_collate_fn_cancer)
