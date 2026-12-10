"""Atomic checkpoint saving, rotation, and training resumption."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class CheckpointState:
    step: int = 0
    epoch: int = 0
    best_metric: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].to(device="cpu", dtype=torch.uint8))
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [s.to(device="cpu", dtype=torch.uint8) for s in state["cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


def _atomic_save(payload: dict[str, Any], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


class CheckpointManager:
    """Manages step checkpoints, latest pointer, best checkpoint, and rotation."""

    def __init__(self, checkpoint_dir: Path, keep_last: int = 3) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.keep_last = max(1, int(keep_last))

    @property
    def latest_path(self) -> Path:
        return self.checkpoint_dir / "latest.pt"

    @property
    def best_path(self) -> Path:
        return self.checkpoint_dir / "best.pt"

    def step_path(self, step: int) -> Path:
        return self.checkpoint_dir / f"step_{step:08d}.pt"

    def list_step_checkpoints(self) -> list[Path]:
        if not self.checkpoint_dir.exists():
            return []
        return sorted(self.checkpoint_dir.glob("step_*.pt"))

    def find_latest(self) -> Path | None:
        if self.latest_path.exists():
            return self.latest_path.resolve()
        ckpts = self.list_step_checkpoints()
        return ckpts[-1] if ckpts else None

    def save(
        self,
        model: torch.nn.Module,
        step: int,
        epoch: int = 0,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        best_metric: float | None = None,
        is_best: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "step": int(step),
            "epoch": int(epoch),
            "best_metric": best_metric,
            "model": model.state_dict(),
            "extra": extra or {},
            "rng": _capture_rng_state(),
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            payload["scheduler"] = scheduler.state_dict()
        if scaler is not None:
            payload["scaler"] = scaler.state_dict()

        ckpt_path = self.step_path(step)
        _atomic_save(payload, ckpt_path)

        # Update latest.pt symlink atomically
        tmp_link = self.checkpoint_dir / ".latest.pt.tmp"
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(ckpt_path.name, tmp_link)
        os.replace(tmp_link, self.latest_path)

        if is_best:
            _atomic_save(payload, self.best_path)

        self._prune_old()
        return ckpt_path

    def _prune_old(self) -> None:
        ckpts = self.list_step_checkpoints()
        if len(ckpts) <= self.keep_last:
            return
        for old in ckpts[: len(ckpts) - self.keep_last]:
            old.unlink(missing_ok=True)

    def load(
        self,
        model: torch.nn.Module,
        path: Path | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = True,
    ) -> CheckpointState:
        ckpt_path = path if path is not None else self.find_latest()
        if ckpt_path is None or not ckpt_path.exists():
            return CheckpointState()

        payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        model.load_state_dict(payload["model"])
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and "scheduler" in payload:
            scheduler.load_state_dict(payload["scheduler"])
        if scaler is not None and "scaler" in payload:
            scaler.load_state_dict(payload["scaler"])
        if restore_rng:
            _restore_rng_state(payload.get("rng"))

        return CheckpointState(
            step=int(payload.get("step", 0)),
            epoch=int(payload.get("epoch", 0)),
            best_metric=payload.get("best_metric"),
            extra=dict(payload.get("extra", {})),
        )
