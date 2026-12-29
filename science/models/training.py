"""使用原生训练循环提供的回调保存进度。"""

import random
from inspect import signature
from pathlib import Path

import numpy as np
import torch

from .history import History
from .weights import load


def seed_all(seed):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)


def random_state():
    engine, values, index, gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(engine, values.tolist(), index, gauss, cached),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore(saved):
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    torch.set_rng_state(saved["torch"])
    if saved["cuda"]:
        torch.cuda.set_rng_state_all(saved["cuda"])


def save(value, path):
    part = path.with_suffix(path.suffix + ".part")
    torch.save(value, part)
    part.replace(path)


class TrainingState:
    """EpiAgent 的训练状态和当前 epoch 已消费的位置。模型权重只写一次。"""

    def __init__(self, root, history, resume, previous):
        self.root, self.history = root, history
        self.previous = previous
        self.step = 0
        if resume:
            history.summary["start_step"] = previous["step"]
            history.summary["executed_iterations"] = previous["step"]
            # 仅续训拷贝选中断点前的曲线，避免混入原训练后续记录。
            path = Path(resume).with_name("training.csv")
            if previous.get("history_bytes") and path.is_file() and path != history.path:
                with path.open("rb") as src, history.path.open("wb") as dst:
                    dst.write(src.read(previous["history_bytes"]))
                history.summary.update(previous.get("summary", {}))
            history.publish()

    def begin(self, loader, steps, cadence, parts, settings):
        self.loader, self.steps, self.cadence = loader, steps, cadence
        self.parts = parts
        if self.previous is None:
            return {}
        self.step = self.previous["step"]
        if steps <= self.step:
            raise ValueError(f"Already trained {self.step} steps. Supply the new total step count.")
        for name, state in self.previous.pop("parts").items():
            parts[name].load_state_dict(state)
        return self.previous["counters"]

    def batches(self):
        previous, self.previous = self.previous, None
        if previous:
            restore(previous["epoch_rng"])
        self.epoch_rng = random_state()
        iterator = iter(self.loader)
        if previous:
            for _ in range(previous["position"]):
                next(iterator)
            restore(previous["rng"])
        yield from iterator

    def complete(self, step, counters):
        final = step == self.steps or getattr(self.parts["model"], "_training_completion", None)
        if not final and step % self.cadence:
            return
        stem = "model" if final else f"checkpoint_{step}"
        parts = {k: p.state_dict() for k, p in self.parts.items()}
        self.history.publish(phase="saving_checkpoint", executed_iterations=step)
        if "classifier" in parts:
            save(
                parts.pop("classifier"), self.root / ("classifier.pth" if final else f"{stem}_classifier.pth")
            )
        save(parts.pop("model"), self.root / (stem + ".pth"))
        save(
            dict(
                step=step,
                parts=parts,
                counters=counters,
                history_bytes=self.history.path.stat().st_size if self.history.path.exists() else 0,
                summary={
                    key: self.history.summary[key]
                    for key in ("records", "train", "val")
                    if key in self.history.summary
                },
                rng=random_state(),
                epoch_rng=self.epoch_rng,
                position=(step - 1) % len(self.loader) + 1,
            ),
            self.root / (stem + ".pt"),
        )


def run_native(train, model, loader, root, metadata, parameters, *, resume=None, classifier=None):
    """EpiAgent 各训练任务共用原生参数、曲线和断点回调。"""
    args = [model, loader] if classifier is None else [model, classifier, loader]
    options = dict(is_logging=False, optimizer_fused=torch.device(metadata["device"]).type == "cuda")
    options.update(parameters)
    call = signature(train).bind(
        *args, num_steps=metadata["steps"], save_dir=str(root), device=metadata["device"], **options
    )
    return train_bound(train, call, root, metadata, resume=resume)


def train_bound(train, call, root, metadata, *, resume=None):
    """清单和 Native 共用一份绑定后的调用、训练历史及续训状态。"""
    call.apply_defaults()
    args = call.arguments
    model = args["model"]
    if args.get("warm_start"):
        # 热启动沿用已选权重，重新创建优化器、进度和随机状态。
        resume = None
    else:
        resume = resume or args.get("resume_checkpoint")
    previous = load(resume) if resume else None
    extra = args.get("extra_steps")
    if extra is not None:
        args["num_steps"] = (previous["step"] if previous else 0) + extra
    metadata["steps"] = args["num_steps"]
    internal = {
        "model",
        "classifier_model",
        "train_dataloader",
        "save_dir",
        "resume_checkpoint",
        "extra_steps",
        "warm_start",
    }
    metadata["training"] = {k: v for k, v in args.items() if k not in internal}
    history = History(root, metadata)
    with history.observe(model):
        model._agent_resume = TrainingState(root, history, resume, previous=previous)
        try:
            return train(*call.args, **call.kwargs)
        finally:
            del model._agent_resume
