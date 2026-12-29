"""每个原生测量点一行。读者按字节游标增量取得完整记录。"""

from asyncio import CancelledError
import csv
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

COLUMNS = (
    "step",
    "epoch",
    "split",
    "loss",
    "learning_rate",
    "aggregation",
    "window_steps",
    "lr_timing",
    "phase",
    "classifier_learning_rate",
    "backbone_learning_rate",
    "cca_loss",
    "sr_loss",
    "classification_loss",
    "acc",
    "kappa",
    "macro_f1",
    "best_val_loss",
    "cca_pos_acc",
    "cca_neg_acc",
    "auroc",
    "auprc",
)


def write_json(path, data):
    part = path.with_suffix(".json.part")
    part.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, default=str))
    part.replace(path)


def directory(out_dir):
    root = Path(out_dir) / "completed"
    root.mkdir(exist_ok=True, parents=True)
    return root


def read_training(out_dir, cursor=0):
    """首读传 0，刷新时传上次返回的 cursor。训练和验证可共享 step。"""
    root = Path(out_dir) / "completed"
    summary = root / "training_summary.json"
    path = root / "training.csv"
    points = []
    if path.exists():
        with path.open("rb") as stream:
            columns = stream.readline().decode().strip().split(",")
            if cursor:
                stream.seek(cursor)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                row = dict(zip(columns, next(csv.reader([line.decode()]))))
                points.append(
                    {
                        k: (
                            v
                            if k in ("split", "phase", "aggregation", "lr_timing")
                            else int(v) if k in ("step", "epoch", "window_steps") else float(v)
                        )
                        for k, v in row.items()
                        if v
                    }
                )
                cursor = stream.tell()
    return dict(
        cursor=cursor, points=points, summary=json.loads(summary.read_text()) if summary.exists() else {}
    )


def training_finished(summary):
    return summary.get("phase") in ("completed", "canceled", "failed")


def request_finish(out_dir):
    """操作仍可能在整理产物，训练结束后不再发送信号。"""
    root = Path(out_dir)
    summary = json.loads((root / "completed/training_summary.json").read_text())
    if not training_finished(summary):
        (root / "finish.request").touch()


def finalize_interrupted(path, phase):
    """子进程已退出。保留最近一次实际记录的步数和指标。"""
    summary = json.loads(path.read_text())
    if not training_finished(summary):
        summary["phase"] = phase
        write_json(path, summary)
    (path.parent.parent / "finish.request").unlink(missing_ok=True)


class History:
    def __init__(self, root, config):
        self.root = root
        self.path = root / "training.csv"
        self.marker = root.parent / "finish.request"
        self.last_write = 0.0
        self.completion = {}
        self.summary = dict(
            requested_iterations=config["steps"], executed_iterations=0, records=0, phase="preparing"
        )
        write_json(root / "training.json", config)
        self.publish()

    def publish(self, **changes):
        self.summary.update(changes)
        write_json(self.root / "training_summary.json", self.summary)
        self.last_write = time.monotonic()
        self.dirty = False

    def measure(
        self,
        step,
        epoch,
        loss,
        learning_rate,
        *,
        split="train",
        aggregation="window_mean",
        window_steps=None,
        lr_timing="after_scheduler",
        phase="",
        **metrics,
    ):
        row = dict(
            step=int(step),
            epoch=int(epoch),
            split=split,
            aggregation=aggregation,
            window_steps=window_steps,
            lr_timing=lr_timing,
            phase=phase,
        )
        for key, value in dict(loss=loss, learning_rate=learning_rate, **metrics).items():
            if value is not None and math.isfinite(float(value)):
                row[key] = float(value)
        with self.path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, COLUMNS)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        self.summary[split] = row
        self.summary["records"] += 1
        self.summary["executed_iterations"] = int(step)
        self.dirty = True

    def iteration(self, done, total, updates):
        self.summary.update(executed_iterations=done, requested_iterations=total)
        if updates is not None:
            self.summary.update(optimizer_updates=updates, amp_skipped_updates=done - updates)
        if self.dirty or not done or done == total or time.monotonic() - self.last_write >= 1:
            self.publish(phase="training")

    def finish_requested(self, step):
        if step < self.summary["requested_iterations"] and self.marker.exists():
            self.completion["completion_reason"] = "user_requested"
            return True
        return False

    @contextmanager
    def observe(self, owner):
        owner._history_observer = self.measure
        owner._training_completion = self.completion
        owner._iteration_observer = self.iteration
        owner._finish_requested = self.finish_requested
        owner._validation_observer = lambda: self.publish(phase="validation")
        try:
            yield
        except BaseException as error:
            self.publish(phase="canceled" if isinstance(error, CancelledError) else "failed")
            raise
        else:
            self.summary.update(getattr(owner, "training_observations", {}))
            self.summary.update(self.completion)
            if hasattr(owner, "_agent_training_config"):
                self.summary["optimizer"] = owner._agent_training_config
            self.summary.setdefault("completion_reason", "completed")
            self.publish(phase="completed")
        finally:
            self.marker.unlink(missing_ok=True)
            del owner._history_observer, owner._iteration_observer, owner._finish_requested
            del owner._training_completion, owner._validation_observer
