"""Learning rate schedules (WSD: warmup-stable-decay)."""

from __future__ import annotations

import math

import torch


def wsd_lr_multiplier(
    step: int,
    warmup_steps: int,
    max_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.0,
) -> float:
    """Compute WSD multiplier at 0-based step: linear warmup, stable 1.0, then 1 - sqrt decay."""
    warmup = max(0, int(warmup_steps))
    total = max(1, int(max_steps))
    decay = max(0, int(decay_steps))
    decay_start = max(warmup, total - decay)

    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    if step < decay_start:
        return 1.0
    if step >= total:
        return float(min_lr_ratio)

    decay_len = max(1, total - decay_start)
    progress = float(step - decay_start) / float(decay_len)
    factor = 1.0 - math.sqrt(progress)
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * factor


def make_wsd_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.0,
    last_epoch: int = -1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Warmup-Stable-Decay scheduler with 1 - sqrt decay over the last decay_steps."""

    def lr_lambda(step: int) -> float:
        return wsd_lr_multiplier(
            step=step,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            decay_steps=decay_steps,
            min_lr_ratio=min_lr_ratio,
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)
