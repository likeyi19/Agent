"""Shared checkpoint writing for the native EpiZoo trainers."""
import os
from datetime import datetime

import torch


def save_checkpoint(trainer, name, *, keep_recent=True):
    if name is None:
        name = f"{datetime.now():%Y%m%d%H%M}_{trainer.global_step}.pth"
    path = os.path.join(trainer.cfg.output_dir, name)
    torch.save(trainer.model.state_dict(), path + ".part")
    os.replace(path + ".part", path)

    if keep_recent:
        trainer.recent_ckpts.append(path)
        while len(trainer.recent_ckpts) > trainer.cfg.keep_last:
            old_path = trainer.recent_ckpts.pop(0)
            if os.path.exists(old_path):
                os.remove(old_path)

    print(f"Checkpoint saved to {path}")
    return path
