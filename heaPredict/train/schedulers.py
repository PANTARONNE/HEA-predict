"""Learning-rate schedules shared by pretraining and finetuning."""
from __future__ import annotations

import math

import torch


def build_lr_scheduler(optimizer: torch.optim.Optimizer, cfg: dict):
    """Build an epoch scheduler with optional linear warmup.

    During N warmup epochs, the learning-rate factor is 1/N, 2/N, ..., 1.
    Afterwards, ``cosine`` decays from the configured base learning rates to
    zero. Because LambdaLR scales each parameter group's own base LR, layered
    backbone/head learning rates retain their configured ratio.
    """
    ocfg = cfg["optim"]
    epochs = int(ocfg["epochs"])
    warmup_epochs = int(ocfg.get("warmup_epochs", 0))
    schedule = str(ocfg.get("scheduler", "cosine")).lower()

    if epochs <= 0:
        raise ValueError(f"optim.epochs must be positive, got {epochs}")
    if not 0 <= warmup_epochs < epochs:
        raise ValueError(
            "optim.warmup_epochs must satisfy 0 <= warmup_epochs < epochs, "
            f"got warmup_epochs={warmup_epochs}, epochs={epochs}"
        )
    if schedule not in {"cosine", "constant", "none"}:
        raise ValueError(
            f"unsupported optim.scheduler={schedule!r}; expected cosine, constant, or none"
        )

    def lr_factor(epoch: int) -> float:
        if warmup_epochs and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        if schedule in {"constant", "none"}:
            return 1.0
        # At the first post-warmup epoch progress is zero. The final scheduler
        # step reaches zero after the last configured training epoch.
        decay_epochs = epochs - warmup_epochs
        progress = (epoch - warmup_epochs) / decay_epochs
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
