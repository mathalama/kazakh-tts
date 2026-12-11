"""Standard filesystem layout under KTTS_DATA."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ENV_DATA_DIR = "KTTS_DATA"


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def kazakhtts2_raw(self) -> Path:
        return self.raw / "kazakhtts2"

    @property
    def kazakhtts2_archives(self) -> Path:
        return self.raw / "kazakhtts2_archives"

    @property
    def processed(self) -> Path:
        return self.root / "processed"

    @property
    def kazakhtts2_processed(self) -> Path:
        return self.processed / "kazakhtts2"

    @property
    def hifitts_raw(self) -> Path:
        return self.raw / "hifitts"

    @property
    def hifitts_archives(self) -> Path:
        return self.raw / "hifitts_archives"

    @property
    def hifitts_processed(self) -> Path:
        return self.processed / "hifitts"

    @property
    def manifests(self) -> Path:
        return self.root / "manifests"

    @property
    def kazakhtts2_manifests(self) -> Path:
        return self.manifests / "kazakhtts2"

    @property
    def hifitts_manifests(self) -> Path:
        return self.manifests / "hifitts"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def teacher(self) -> Path:
        return self.root / "teacher"


def get_data_dir(override: str | Path | None = None) -> Path:
    """Resolve KTTS_DATA from explicit override or environment variable."""
    if override is not None:
        return Path(override).expanduser().resolve()
    env_val = os.environ.get(ENV_DATA_DIR)
    if not env_val:
        raise RuntimeError(
            f"{ENV_DATA_DIR} is not set. Export {ENV_DATA_DIR}=/path/to/data "
            "or pass --data-dir explicitly."
        )
    return Path(env_val).expanduser().resolve()


def get_data_paths(override: str | Path | None = None) -> DataPaths:
    return DataPaths(root=get_data_dir(override))
