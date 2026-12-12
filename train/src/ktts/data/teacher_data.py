"""Datasets, bucket batching, and text-to-ID wrapper for teacher training."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

from ktts.data.dataset import load_manifest
from ktts.data.edges import add_edge_spaces
from ktts.data.prepare import Alphabet
from ktts.data.text import normalize_text


def text_to_ids(text: str, alphabet: Alphabet, edge_spaces: bool = False) -> list[int]:
    """Normalize raw text and encode to token IDs; raise ValueError if rejected."""
    norm, reason = normalize_text(text)
    if norm is None:
        raise ValueError(f"Text rejected by normalize_text ({reason}): {text!r}")
    ids = alphabet.encode(norm)
    if not ids:
        raise ValueError(f"Normalized text produced empty token sequence: {text!r}")
    if edge_spaces:
        ids = add_edge_spaces(ids, alphabet)
    return ids


def load_exclude_list(path: Path) -> set[str]:
    """Load utterance IDs to exclude (one utt_id per line)."""
    excluded: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            excluded.add(line)
    return excluded


def load_exclude_lists(
    exclude_cfg: str | Path | list[str | Path] | tuple[str | Path, ...] | None,
    data_root: Path | None = None,
) -> set[str] | None:
    """Load utterance IDs from a single exclude file or a union of multiple files."""
    if not exclude_cfg:
        return None
    paths = [exclude_cfg] if isinstance(exclude_cfg, (str, Path)) else list(exclude_cfg)
    excluded: set[str] = set()
    for item in paths:
        if not item:
            continue
        excluded.update(load_exclude_list(_resolve_path(item, data_root)))
    return excluded


def _resolve_path(path_str: str | Path, data_root: Path | None) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return data_root / p if data_root is not None else p


class BucketBatchSampler(Sampler[list[int]]):
    """Groups variable-length utterances into batches bounded by max_frames_per_batch."""

    def __init__(
        self,
        lengths: list[int],
        max_frames_per_batch: int,
        shuffle: bool = True,
        seed: int = 42,
        bucket_noise: float = 0.05,
        weights: list[float] | None = None,
    ) -> None:
        if max_frames_per_batch <= 0:
            raise ValueError("max_frames_per_batch must be positive")
        if weights is not None and len(weights) != len(lengths):
            raise ValueError(f"weights length ({len(weights)}) must match lengths ({len(lengths)})")
        self.lengths = lengths
        self.max_frames_per_batch = int(max_frames_per_batch)
        self.shuffle = shuffle
        self.seed = seed
        self.bucket_noise = bucket_noise
        self.weights = weights
        self._epoch = 0
        self._skip_batches = 0
        self._batches: list[list[int]] = self._build_batches(seed)

    def _build_batches(self, seed: int) -> list[list[int]]:
        rng = random.Random(seed)
        if self.weights is None:
            indices = list(range(len(self.lengths)))
        else:
            indices = []
            for i, w in enumerate(self.weights):
                if w <= 0.0:
                    continue
                n_full = int(math.floor(w))
                frac = w - n_full
                if n_full > 0:
                    indices.extend([i] * n_full)
                if frac > 0.0 and rng.random() < frac:
                    indices.append(i)
        if self.shuffle and self.bucket_noise > 0:
            indices.sort(
                key=lambda i: (
                    self.lengths[i] * (1.0 + rng.uniform(-self.bucket_noise, self.bucket_noise))
                )
            )
        else:
            indices.sort(key=lambda i: self.lengths[i])

        batches: list[list[int]] = []
        current: list[int] = []
        cur_max = 0
        for idx in indices:
            length = self.lengths[idx]
            new_max = max(cur_max, length)
            if current and new_max * (len(current) + 1) > self.max_frames_per_batch:
                batches.append(current)
                current = [idx]
                cur_max = length
            else:
                current.append(idx)
                cur_max = new_max
        if current:
            batches.append(current)

        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def set_epoch(self, epoch: int, skip_batches: int = 0) -> None:
        self._epoch = int(epoch)
        self._skip_batches = max(0, int(skip_batches))
        self._batches = self._build_batches(self.seed + self._epoch)

    def __iter__(self) -> Iterator[list[int]]:
        batches = self._batches[self._skip_batches :] if self._skip_batches > 0 else self._batches
        for batch in batches:
            if self._skip_batches > 0:
                self._skip_batches = 0
            yield batch

    def __len__(self) -> int:
        return len(self._batches)


class AlignerDataset(Dataset[dict[str, Any]]):
    """Dataset yielding waveforms and encoded character IDs for aligner training."""

    def __init__(
        self,
        manifest_path: Path,
        alphabet: Alphabet,
        data_root: Path | None = None,
        hop_length: int = 240,
        max_frames: int | None = None,
    ) -> None:
        self.alphabet = alphabet
        self.data_root = data_root
        self.hop_length = hop_length

        raw_records = load_manifest(manifest_path)
        self.records: list[dict[str, Any]] = []
        self.lengths: list[int] = []

        for rec in raw_records:
            num_samples = int(rec["num_samples"])
            n_frames = num_samples // hop_length
            text_ids = alphabet.encode(rec["text"])
            if not text_ids or n_frames < len(text_ids):
                continue
            if max_frames is not None and n_frames > max_frames:
                continue
            self.records.append(rec)
            self.lengths.append(n_frames)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        audio_path = _resolve_path(rec["audio_path"], self.data_root)
        wav, _ = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        n_frames = len(wav) // self.hop_length
        wav = wav[: n_frames * self.hop_length]
        text_ids = self.alphabet.encode(rec["text"])
        return {
            "utt_id": rec["utt_id"],
            "speaker": rec.get("speaker", ""),
            "text": rec["text"],
            "text_ids": torch.tensor(text_ids, dtype=torch.long),
            "wav": torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
            "mel_len": n_frames,
        }


def collate_aligner_batch(
    items: list[dict[str, Any]],
    pad_id: int = 0,
) -> dict[str, Any]:
    bsz = len(items)
    max_text = max(len(it["text_ids"]) for it in items)
    max_wav = max(len(it["wav"]) for it in items)

    text_ids = torch.full((bsz, max_text), pad_id, dtype=torch.long)
    text_lens = torch.zeros(bsz, dtype=torch.long)
    wavs = torch.zeros((bsz, max_wav), dtype=torch.float32)
    mel_lens = torch.zeros(bsz, dtype=torch.long)

    for i, it in enumerate(items):
        tl = len(it["text_ids"])
        wl = len(it["wav"])
        text_ids[i, :tl] = it["text_ids"]
        text_lens[i] = tl
        wavs[i, :wl] = it["wav"]
        mel_lens[i] = it["mel_len"]

    return {
        "utt_id": [it["utt_id"] for it in items],
        "speaker": [it["speaker"] for it in items],
        "text": [it["text"] for it in items],
        "text_ids": text_ids,
        "text_lens": text_lens,
        "wav": wavs,
        "mel_lens": mel_lens,
    }


class TeacherDataset(Dataset[dict[str, Any]]):
    """Dataset of pre-extracted latents (.npy float16) and durations (.npy int16)."""

    def __init__(
        self,
        manifest_path: Path,
        alphabet: Alphabet,
        teacher_dir: Path | None = None,
        max_latent_frames: int | None = None,
        exclude_ids: set[str] | None = None,
        speakers: list[str] | None = None,
    ) -> None:
        self.alphabet = alphabet
        self.base_dir = teacher_dir or manifest_path.parent
        raw_records = load_manifest(manifest_path)

        self.records: list[dict[str, Any]] = []
        self.lengths: list[int] = []
        self.excluded_count: int = 0
        self.excluded_by_speaker: dict[str, int] = {}
        self.counts_by_speaker: dict[str, int] = {}

        for rec in raw_records:
            spk = str(rec.get("speaker", ""))
            if exclude_ids and rec["utt_id"] in exclude_ids:
                self.excluded_count += 1
                self.excluded_by_speaker[spk] = self.excluded_by_speaker.get(spk, 0) + 1
                continue
            n_lat = int(rec["num_latent_frames"])
            if n_lat <= 0:
                continue
            if max_latent_frames is not None and n_lat > max_latent_frames:
                continue
            self.records.append(rec)
            self.lengths.append(n_lat)
            self.counts_by_speaker[spk] = self.counts_by_speaker.get(spk, 0) + 1

        if speakers is not None:
            self.speakers = list(speakers)
        else:
            self.speakers = sorted(
                {str(r.get("speaker", "")) for r in self.records if r.get("speaker")}
            )
        self.speaker_to_id: dict[str, int] = {name: i + 1 for i, name in enumerate(self.speakers)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        lat_path = _resolve_path(rec["latent_path"], self.base_dir)
        dur_path = _resolve_path(rec["duration_path"], self.base_dir)

        lat = np.load(lat_path).astype(np.float32)  # (C, T_z)
        dur = np.load(dur_path).astype(np.int64)  # (L,)
        text_ids = self.alphabet.encode(rec["text"])

        spk = str(rec.get("speaker", ""))
        return {
            "utt_id": rec["utt_id"],
            "speaker": spk,
            "speaker_id": self.speaker_to_id.get(spk, 0),
            "text": rec["text"],
            "text_ids": torch.tensor(text_ids, dtype=torch.long),
            "latents": torch.from_numpy(np.ascontiguousarray(lat.T)),  # (T_z, C)
            "durations": torch.from_numpy(np.ascontiguousarray(dur)),  # (L,)
        }


def collate_teacher_batch(
    items: list[dict[str, Any]],
    pad_id: int = 0,
) -> dict[str, Any]:
    bsz = len(items)
    max_text = max(len(it["text_ids"]) for it in items)
    max_lat = max(it["latents"].shape[0] for it in items)
    latent_dim = items[0]["latents"].shape[1]

    text_ids = torch.full((bsz, max_text), pad_id, dtype=torch.long)
    text_lens = torch.zeros(bsz, dtype=torch.long)
    durations = torch.zeros((bsz, max_text), dtype=torch.long)
    latents = torch.zeros((bsz, max_lat, latent_dim), dtype=torch.float32)
    latent_lens = torch.zeros(bsz, dtype=torch.long)

    for i, it in enumerate(items):
        tl = len(it["text_ids"])
        ll = it["latents"].shape[0]
        text_ids[i, :tl] = it["text_ids"]
        text_lens[i] = tl
        durations[i, :tl] = it["durations"]
        latents[i, :ll] = it["latents"]
        latent_lens[i] = ll

    return {
        "utt_id": [it["utt_id"] for it in items],
        "speaker": [it["speaker"] for it in items],
        "speaker_ids": torch.tensor(
            [int(it.get("speaker_id", 0)) for it in items], dtype=torch.long
        ),
        "text": [it["text"] for it in items],
        "text_ids": text_ids,
        "text_lens": text_lens,
        "durations": durations,
        "latents": latents,
        "latent_lens": latent_lens,
    }


def estimate_epoch_steps(num_batches: int, max_steps: int) -> float:
    if num_batches <= 0:
        return math.nan
    return max_steps / num_batches
