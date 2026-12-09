"""Disk-backed PyTorch datasets reading prepared audio chunks without caching waveforms in RAM."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from ktts.data.prepare import Alphabet


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _resolve_audio_path(raw_path: str, data_root: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if data_root is not None:
        return data_root / p
    return p


class AudioSegmentDataset(Dataset):
    """Reads fixed-length random or deterministic audio segments directly from disk via seek."""

    def __init__(
        self,
        manifest_path: Path,
        segment_samples: int,
        data_root: Path | None = None,
        random_crop: bool = True,
    ) -> None:
        self.records = load_manifest(manifest_path)
        self.segment_samples = int(segment_samples)
        self.data_root = data_root
        self.random_crop = random_crop

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        audio_path = _resolve_audio_path(rec["audio_path"], self.data_root)
        num_samples = int(rec["num_samples"])

        with sf.SoundFile(str(audio_path), mode="r") as f:
            total = len(f)
            if total >= self.segment_samples:
                max_start = total - self.segment_samples
                start = random.randint(0, max_start) if self.random_crop else max_start // 2
                f.seek(start)
                wav = f.read(self.segment_samples, dtype="float32", always_2d=False)
            else:
                wav = f.read(total, dtype="float32", always_2d=False)
                pad = self.segment_samples - len(wav)
                wav = np.pad(wav, (0, pad), mode="constant")

        if wav.ndim > 1:
            wav = wav.mean(axis=1)

        return {
            "utt_id": rec["utt_id"],
            "speaker": rec["speaker"],
            "audio": torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
            "sample_rate": int(rec["sample_rate"]),
            "num_samples": num_samples,
        }


class UtteranceDataset(Dataset):
    """Reads full utterances and encoded text tokens on demand from disk."""

    def __init__(
        self,
        manifest_path: Path,
        alphabet: Alphabet | None = None,
        data_root: Path | None = None,
    ) -> None:
        self.records = load_manifest(manifest_path)
        self.alphabet = alphabet
        self.data_root = data_root

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        audio_path = _resolve_audio_path(rec["audio_path"], self.data_root)
        wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)

        item: dict[str, Any] = {
            "utt_id": rec["utt_id"],
            "speaker": rec["speaker"],
            "text": rec["text"],
            "audio": torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
            "sample_rate": int(sr),
        }
        if self.alphabet is not None:
            item["token_ids"] = torch.tensor(self.alphabet.encode(rec["text"]), dtype=torch.long)
        return item
