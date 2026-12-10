"""Preprocess KazakhTTS2: 24 kHz resample, trim, loudness norm, manifests, and alphabet."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

from ktts.data.analyze import RawEntry, discover_kazakhtts2
from ktts.data.text import KAZAKH_LETTERS, PUNCT, clean_raw_text, normalize_text


@dataclass(frozen=True)
class PrepareConfig:
    target_sr: int = 24000
    top_db: float = 40.0
    pad_ms: float = 50.0
    target_dbfs: float = -20.0
    peak_ceiling_dbfs: float = -1.0
    min_duration_sec: float = 0.5
    max_duration_sec: float = 20.0
    val_ratio: float = 0.02
    test_ratio: float = 0.02
    seed: int = 42


@dataclass(frozen=True)
class Alphabet:
    tokens: list[str]
    counts: dict[str, int]

    PAD_TOKEN: str = "<pad>"
    UNK_TOKEN: str = "<unk>"

    @property
    def char_to_id(self) -> dict[str, int]:
        return {ch: idx for idx, ch in enumerate(self.tokens)}

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return 1

    def encode(self, text: str) -> list[int]:
        mapping = self.char_to_id
        unk = self.unk_id
        return [mapping.get(ch, unk) for ch in text]

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            if 0 <= i < len(self.tokens):
                tok = self.tokens[i]
                if tok not in (self.PAD_TOKEN, self.UNK_TOKEN):
                    out.append(tok)
        return "".join(out)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pad_token": self.PAD_TOKEN,
            "unk_token": self.UNK_TOKEN,
            "tokens": self.tokens,
            "counts": self.counts,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Alphabet:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(tokens=payload["tokens"], counts=payload.get("counts", {}))

    @classmethod
    def default(cls, counts: dict[str, int] | None = None) -> Alphabet:
        chars = [" ", *KAZAKH_LETTERS, *PUNCT]
        tokens = [cls.PAD_TOKEN, cls.UNK_TOKEN, *chars]
        token_counts = {ch: int(counts.get(ch, 0)) if counts else 0 for ch in chars}
        return cls(tokens=tokens, counts=token_counts)

    @classmethod
    def from_texts(cls, texts: list[str], min_count: int = 1) -> Alphabet:
        counter: Counter[str] = Counter()
        for t in texts:
            counter.update(t)
        chars = sorted(ch for ch, cnt in counter.items() if cnt >= min_count)
        tokens = [cls.PAD_TOKEN, cls.UNK_TOKEN, *chars]
        counts = {ch: counter[ch] for ch in chars}
        return cls(tokens=tokens, counts=counts)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 audio using polyphase filtering."""
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    resampled = resample_poly(audio.astype(np.float64, copy=False), up, down)
    return resampled.astype(np.float32)


def trim_silence(
    audio: np.ndarray,
    sr: int,
    top_db: float = 40.0,
    pad_ms: float = 50.0,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Trim leading and trailing silence below top_db relative to peak frame RMS."""
    if audio.size == 0:
        return audio
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop_len = max(1, int(sr * hop_ms / 1000.0))
    if len(audio) <= frame_len:
        return audio

    sq = np.square(audio.astype(np.float64, copy=False))
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, len(audio) - frame_len + 1, hop_len)
    rms = np.sqrt(np.maximum((csum[starts + frame_len] - csum[starts]) / frame_len, 0.0))

    max_rms = float(rms.max())
    if max_rms <= 1e-12:
        return np.zeros(0, dtype=np.float32)

    thresh = max_rms * (10.0 ** (-top_db / 20.0))
    active = np.flatnonzero(rms >= thresh)
    if active.size == 0:
        return np.zeros(0, dtype=np.float32)

    pad_samples = int(sr * pad_ms / 1000.0)
    start_sample = max(0, int(starts[active[0]]) - pad_samples)
    end_sample = min(len(audio), int(starts[active[-1]] + frame_len) + pad_samples)
    return audio[start_sample:end_sample].astype(np.float32, copy=False)


def normalize_loudness(
    audio: np.ndarray,
    target_dbfs: float = -20.0,
    peak_ceiling_dbfs: float = -1.0,
) -> tuple[np.ndarray, bool]:
    """RMS-normalize audio to target_dbfs while respecting peak_ceiling_dbfs.

    Returns (normalized_audio, peak_limited).
    """
    if audio.size == 0:
        return audio, False
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    if rms <= 1e-12:
        return audio.astype(np.float32, copy=False), False

    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = target_rms / rms
    peak_ceiling = 10.0 ** (peak_ceiling_dbfs / 20.0)
    peak = float(np.max(np.abs(audio)))
    peak_limited = False
    if peak * gain > peak_ceiling:
        gain = peak_ceiling / peak
        peak_limited = True
    return (audio * gain).astype(np.float32), peak_limited


def resolve_stored_path(wav_path: Path, rel_base: Path | None) -> str:
    if rel_base is not None and wav_path.is_relative_to(rel_base):
        return str(wav_path.relative_to(rel_base))
    return str(wav_path)


def process_audio_file(
    audio_path: Path,
    out_wav_path: Path,
    cfg: PrepareConfig,
) -> tuple[tuple[int, float, bool] | None, str | None]:
    """Read, resample to target_sr, trim silence, filter duration, normalize, and save PCM_16 wav.

    Returns ((num_samples, duration, peak_limited), None) on success, or (None, drop_reason).
    """
    try:
        audio, orig_sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    except Exception:
        return None, "audio_read_error"

    if audio.size == 0:
        return None, "empty_audio"
    if not np.isfinite(audio).all():
        return None, "non_finite_audio"
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    audio = resample_audio(audio, orig_sr, cfg.target_sr)
    audio = trim_silence(audio, cfg.target_sr, top_db=cfg.top_db, pad_ms=cfg.pad_ms)
    if audio.size == 0:
        return None, "silent_audio"

    duration = len(audio) / cfg.target_sr
    if duration < cfg.min_duration_sec:
        return None, "too_short"
    if duration > cfg.max_duration_sec:
        return None, "too_long"

    audio, peak_limited = normalize_loudness(
        audio,
        target_dbfs=cfg.target_dbfs,
        peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
    )

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_path), audio, cfg.target_sr, subtype="PCM_16")
    return (int(len(audio)), duration, peak_limited), None


def _process_one(
    task: tuple[RawEntry, Path, Path | None, PrepareConfig],
) -> tuple[dict[str, Any] | None, str | None, bool]:
    entry, out_audio_dir, rel_base, cfg = task
    if entry.audio_path is None:
        return None, "missing_audio", False
    if entry.text_path is None:
        return None, "missing_text", False

    try:
        raw_content = entry.text_path.read_text(encoding="utf-8")
    except Exception:
        return None, "text_read_error", False
    text, drop_reason = normalize_text(raw_content)
    if text is None:
        return None, drop_reason or "empty_text", False
    raw_text = clean_raw_text(raw_content)

    wav_path = out_audio_dir / entry.speaker / f"{entry.utt_id}.wav"
    audio_result, audio_err = process_audio_file(entry.audio_path, wav_path, cfg)
    if audio_result is None:
        return None, audio_err or "audio_read_error", False

    num_samples, duration, peak_limited = audio_result
    stored_path = resolve_stored_path(wav_path, rel_base)
    record = {
        "utt_id": entry.utt_id,
        "speaker": entry.speaker,
        "domain": entry.domain,
        "audio_path": stored_path,
        "sample_rate": cfg.target_sr,
        "num_samples": num_samples,
        "duration": round(duration, 4),
        "raw_text": raw_text,
        "text": text,
        "peak_limited": peak_limited,
    }
    return record, None, peak_limited


def split_speaker_records(
    records: list[dict[str, Any]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split a speaker's utterances into train/val/test."""
    items = sorted(records, key=lambda r: r["utt_id"])
    rng = random.Random(seed)
    rng.shuffle(items)

    n = len(items)
    if n < 3:
        return items, [], []

    n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
    n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
    if n_test + n_val >= n:
        n_test = 1 if test_ratio > 0 else 0
        n_val = 1 if val_ratio > 0 and n - n_test > 1 else 0

    test = items[:n_test]
    val = items[n_test : n_test + n_val]
    train = items[n_test + n_val :]
    return train, val, test


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def prepare_kazakhtts2(
    raw_dir: Path,
    processed_dir: Path,
    manifests_dir: Path,
    rel_base: Path | None = None,
    config: PrepareConfig | None = None,
    workers: int = 4,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Preprocess raw KazakhTTS2 into 24 kHz wavs, train/val/test manifests, and alphabet."""
    cfg = config or PrepareConfig()
    entries = discover_kazakhtts2(raw_dir)
    if not entries:
        raise FileNotFoundError(f"No KazakhTTS2 Audio/Transcripts pairs found under {raw_dir}")

    processed_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(e, processed_dir, rel_base, cfg) for e in entries]
    if workers > 1 and len(tasks) > 64:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            it = ex.map(_process_one, tasks, chunksize=16)
            if show_progress:
                it = tqdm(it, total=len(tasks), desc="Preparing KazakhTTS2")
            outcomes = list(it)
    else:
        it = (_process_one(t) for t in tasks)
        if show_progress:
            it = tqdm(it, total=len(tasks), desc="Preparing KazakhTTS2")
        outcomes = list(it)

    processed: list[dict[str, Any]] = []
    drop_counts: Counter[str] = Counter()
    drop_by_speaker: dict[str, Counter[str]] = defaultdict(Counter)
    peak_limited_count = 0
    for entry, (rec, drop_reason, peak_limited) in zip(entries, outcomes, strict=True):
        if rec is not None:
            processed.append(rec)
            if peak_limited:
                peak_limited_count += 1
        elif drop_reason is not None:
            drop_counts[drop_reason] += 1
            drop_by_speaker[entry.speaker][drop_reason] += 1

    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in processed:
        by_speaker[rec["speaker"]].append(rec)

    all_train: list[dict[str, Any]] = []
    all_val: list[dict[str, Any]] = []
    all_test: list[dict[str, Any]] = []
    speaker_stats: dict[str, Any] = {}

    for idx, spk in enumerate(sorted(by_speaker)):
        train, val, test = split_speaker_records(
            by_speaker[spk],
            val_ratio=cfg.val_ratio,
            test_ratio=cfg.test_ratio,
            seed=cfg.seed + idx,
        )
        spk_manifest_dir = manifests_dir / spk
        write_jsonl(train, spk_manifest_dir / "train.jsonl")
        write_jsonl(val, spk_manifest_dir / "val.jsonl")
        write_jsonl(test, spk_manifest_dir / "test.jsonl")

        all_train.extend(train)
        all_val.extend(val)
        all_test.extend(test)
        speaker_stats[spk] = {
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "hours": round(sum(r["duration"] for r in by_speaker[spk]) / 3600.0, 4),
        }

    all_dir = manifests_dir / "all"
    write_jsonl(all_train, all_dir / "train.jsonl")
    write_jsonl(all_val, all_dir / "val.jsonl")
    write_jsonl(all_test, all_dir / "test.jsonl")

    train_char_counts: Counter[str] = Counter()
    for r in all_train or processed:
        train_char_counts.update(r["text"])
    alphabet = Alphabet.default(counts=dict(train_char_counts))
    alphabet_path = manifests_dir / "alphabet.json"
    alphabet.save(alphabet_path)

    summary = {
        "config": asdict(cfg),
        "raw_entries": len(entries),
        "kept_entries": len(processed),
        "dropped_entries": len(entries) - len(processed),
        "dropped_by_reason": dict(sorted(drop_counts.items())),
        "dropped_by_speaker": {
            spk: dict(sorted(counts.items())) for spk, counts in sorted(drop_by_speaker.items())
        },
        "peak_limited_entries": peak_limited_count,
        "total_hours": round(sum(r["duration"] for r in processed) / 3600.0, 4),
        "alphabet_size": len(alphabet.tokens),
        "alphabet_path": str(alphabet_path),
        "speakers": speaker_stats,
    }
    (manifests_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
