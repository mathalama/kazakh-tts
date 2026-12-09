"""TensorBoard experiment logger."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter


class ExperimentLogger:
    """Thin TensorBoard wrapper for scalars, audio, text, and run config."""

    def __init__(self, run_dir: Path, flush_secs: int = 30) -> None:
        self.run_dir = Path(run_dir)
        self.tb_dir = self.run_dir / "tb"
        self.tb_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.tb_dir), flush_secs=flush_secs)

    def log_config(self, config: dict[str, Any]) -> None:
        cfg_path = self.run_dir / "config.yaml"
        text = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
        cfg_path.write_text(text, encoding="utf-8")
        self.writer.add_text("config", f"```yaml\n{text}\n```", global_step=0)

    def log_scalars(self, metrics: dict[str, float], step: int, prefix: str = "") -> None:
        for key, value in metrics.items():
            tag = f"{prefix}/{key}" if prefix else key
            self.writer.add_scalar(tag, float(value), global_step=step)

    def log_audio(
        self,
        tag: str,
        wav: torch.Tensor | np.ndarray,
        sample_rate: int,
        step: int,
    ) -> None:
        if isinstance(wav, np.ndarray):
            tensor = torch.from_numpy(wav)
        else:
            tensor = wav.detach().cpu()
        tensor = tensor.float().flatten().unsqueeze(0)
        tensor = torch.clamp(tensor, -1.0, 1.0)
        self.writer.add_audio(tag, tensor, global_step=step, sample_rate=sample_rate)

    def log_text(self, tag: str, text: str, step: int) -> None:
        self.writer.add_text(tag, text, global_step=step)

    def flush(self) -> None:
        self.writer.flush()

    def close(self) -> None:
        self.writer.flush()
        self.writer.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
