"""Audio audit metrics, blind A/B comparison helpers, and speaker similarity embedder."""

from __future__ import annotations

import json
import math
import random
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.stats import binomtest

from ktts.data.prepare import resample_audio

WAVLM_SV_MODEL = "microsoft/wavlm-base-plus-sv"
WAVLM_SR = 16000


@dataclass(frozen=True)
class AudioAudit:
    peak_dbfs: float
    clip_frac: float
    noise_floor_db: float
    speech_level_db: float
    snr_db: float
    lead_silence_ms: float
    trail_silence_ms: float
    duration_sec: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def audit_waveform(
    audio: np.ndarray,
    sr: int,
    *,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
    silence_top_db: float = 40.0,
    clip_threshold: float = 0.999,
) -> AudioAudit:
    """Compute peak, clipping, 20 ms frame RMS percentiles (noise/speech/SNR), and edge silence."""
    wav = np.asarray(audio, dtype=np.float64)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    n_samples = wav.size
    if n_samples == 0:
        return AudioAudit(
            peak_dbfs=-240.0,
            clip_frac=0.0,
            noise_floor_db=-240.0,
            speech_level_db=-240.0,
            snr_db=0.0,
            lead_silence_ms=0.0,
            trail_silence_ms=0.0,
            duration_sec=0.0,
        )

    abs_wav = np.abs(wav)
    peak = float(np.max(abs_wav))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
    clip_frac = float(np.mean(abs_wav >= clip_threshold))
    dur_sec = n_samples / float(sr)

    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop_len = max(1, int(sr * hop_ms / 1000.0))

    if n_samples < frame_len:
        rms = np.array([math.sqrt(float(np.mean(np.square(wav))))], dtype=np.float64)
        starts = np.array([0], dtype=np.int64)
        eff_frame_len = n_samples
    else:
        sq = np.square(wav)
        csum = np.concatenate(([0.0], np.cumsum(sq)))
        starts = np.arange(0, n_samples - frame_len + 1, hop_len, dtype=np.int64)
        rms = np.sqrt(np.maximum((csum[starts + frame_len] - csum[starts]) / frame_len, 0.0))
        eff_frame_len = frame_len

    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    noise_floor_db = float(np.percentile(rms_db, 10))
    speech_level_db = float(np.percentile(rms_db, 90))
    snr_db = speech_level_db - noise_floor_db

    max_rms = float(rms.max())
    if max_rms <= 1e-12:
        lead_ms = dur_sec * 1000.0
        trail_ms = dur_sec * 1000.0
    else:
        thresh = max_rms * (10.0 ** (-silence_top_db / 20.0))
        active = np.flatnonzero(rms >= thresh)
        if active.size == 0:
            lead_ms = dur_sec * 1000.0
            trail_ms = dur_sec * 1000.0
        else:
            start_sample = int(starts[active[0]])
            end_sample = int(starts[active[-1]]) + eff_frame_len
            lead_ms = start_sample / float(sr) * 1000.0
            trail_ms = max(0, n_samples - end_sample) / float(sr) * 1000.0

    return AudioAudit(
        peak_dbfs=peak_dbfs,
        clip_frac=clip_frac,
        noise_floor_db=noise_floor_db,
        speech_level_db=speech_level_db,
        snr_db=snr_db,
        lead_silence_ms=lead_ms,
        trail_silence_ms=trail_ms,
        duration_sec=dur_sec,
    )


def audit_wav_file(wav_path: Path) -> AudioAudit:
    """Read a WAV file and run `audit_waveform`."""
    wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    return audit_waveform(wav, sr)


def summarize_metric(values: list[float]) -> dict[str, float]:
    """Compute mean, median, p05, and p95 for a non-empty list of floats."""
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "p05": round(float(np.percentile(arr, 5)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }


def summarize_audit_rows(
    rows: list[dict[str, Any]],
    metric_keys: list[str],
) -> dict[str, Any]:
    """Build per-speaker and overall summary statistics from audit rows."""
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_speaker[str(row.get("speaker", "unknown"))].append(row)

    def _agg(group: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"count": len(group)}
        for key in metric_keys:
            vals = [float(r[key]) for r in group if r.get(key) is not None]
            if vals:
                out[key] = summarize_metric(vals)
        trail_vals = [
            float(r["trail_silence_ms"]) for r in group if r.get("trail_silence_ms") is not None
        ]
        if trail_vals:
            out["zero_trail_silence_count"] = sum(1 for v in trail_vals if v < 10.0)
            out["zero_trail_silence_frac"] = round(
                out["zero_trail_silence_count"] / len(trail_vals), 4
            )
        return out

    summary: dict[str, Any] = {"all": _agg(rows), "by_speaker": {}}
    for spk in sorted(by_speaker):
        summary["by_speaker"][spk] = _agg(by_speaker[spk])
    return summary


def make_blind_ab(
    a_dir: Path,
    b_dir: Path,
    out_dir: Path,
    *,
    ref_dir: Path | None = None,
    seed: int = 42,
    limit: int | None = None,
) -> dict[str, Any]:
    """Create randomized blind A/B trial folders, `.key.json`, and `answers.txt`."""
    a_map = {p.stem: p for p in a_dir.glob("*.wav")}
    b_map = {p.stem: p for p in b_dir.glob("*.wav")}
    common = sorted(a_map.keys() & b_map.keys())
    if not common:
        raise ValueError(f"No common WAV files between {a_dir} and {b_dir}")

    rng = random.Random(seed)
    rng.shuffle(common)
    if limit is not None and limit > 0:
        common = common[:limit]

    out_dir.mkdir(parents=True, exist_ok=True)
    width = max(2, len(str(len(common))))
    trials: list[dict[str, Any]] = []
    answer_lines = [
        "# Blind A/B answers: write 1 or 2 for each trial (which sounds better / closer to ref).",
    ]

    for idx, utt_id in enumerate(common, start=1):
        trial_name = f"trial_{idx:0{width}d}"
        trial_dir = out_dir / trial_name
        trial_dir.mkdir(parents=True, exist_ok=True)

        if rng.random() < 0.5:
            first, second = "A", "B"
            p1, p2 = a_map[utt_id], b_map[utt_id]
        else:
            first, second = "B", "A"
            p1, p2 = b_map[utt_id], a_map[utt_id]

        shutil.copy2(p1, trial_dir / "1.wav")
        shutil.copy2(p2, trial_dir / "2.wav")
        has_ref = False
        if ref_dir is not None:
            ref_path = ref_dir / f"{utt_id}.wav"
            if ref_path.exists():
                shutil.copy2(ref_path, trial_dir / "ref.wav")
                has_ref = True

        trials.append(
            {
                "trial": trial_name,
                "utt_id": utt_id,
                "1": first,
                "2": second,
                "has_ref": has_ref,
            }
        )
        answer_lines.append(f"{trial_name}\t")

    key = {
        "a_dir": str(a_dir),
        "b_dir": str(b_dir),
        "ref_dir": str(ref_dir) if ref_dir is not None else None,
        "seed": seed,
        "trials": trials,
    }
    (out_dir / ".key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "answers.txt").write_text("\n".join(answer_lines) + "\n", encoding="utf-8")
    return key


def score_blind_ab(ab_dir: Path) -> dict[str, Any]:
    """Read `.key.json` and `answers.txt` and compute A/B counts and two-sided binomial p."""
    key_path = ab_dir / ".key.json"
    ans_path = ab_dir / "answers.txt"
    if not key_path.exists():
        raise FileNotFoundError(f"Missing key file: {key_path}")
    if not ans_path.exists():
        raise FileNotFoundError(f"Missing answers file: {ans_path}")

    key = json.loads(key_path.read_text(encoding="utf-8"))
    trials = key["trials"]
    trial_map = {t["trial"]: t for t in trials}

    choices: dict[str, str] = {}
    bare_idx = 0
    for raw_line in ans_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(":", " ").split()
        if len(parts) == 1:
            if parts[0] in ("1", "2"):
                if bare_idx < len(trials):
                    choices[trials[bare_idx]["trial"]] = parts[0]
                    bare_idx += 1
            elif parts[0] in trial_map:
                # Unanswered template line like "trial_01\t"
                continue
            else:
                raise ValueError(f"Invalid answer line: {raw_line!r}")
        elif len(parts) >= 2:
            trial_name, pick = parts[0], parts[1]
            if trial_name not in trial_map:
                raise ValueError(f"Unknown trial {trial_name!r} in answers.txt")
            if pick not in ("1", "2"):
                raise ValueError(f"Invalid choice {pick!r} for {trial_name}; expected '1' or '2'")
            choices[trial_name] = pick

    wins_a = 0
    wins_b = 0
    for trial_name, pick in choices.items():
        winner = trial_map[trial_name][pick]
        if winner == "A":
            wins_a += 1
        elif winner == "B":
            wins_b += 1

    n_answered = wins_a + wins_b
    p_value = (
        float(binomtest(wins_a, n_answered, p=0.5, alternative="two-sided").pvalue)
        if n_answered > 0
        else 1.0
    )
    return {
        "a_dir": key.get("a_dir"),
        "b_dir": key.get("b_dir"),
        "total_trials": len(trials),
        "answered": n_answered,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "p_value": p_value,
    }


class WavLMSpeakerEmbedder:
    """Computes L2-normalized x-vector speaker embeddings with WavLMForXVector."""

    def __init__(self, model_id: str = WAVLM_SV_MODEL, device: str | None = None) -> None:
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = WavLMForXVector.from_pretrained(model_id).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def embed_file(self, wav_path: Path) -> torch.Tensor:
        wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != WAVLM_SR:
            wav = resample_audio(wav, sr, WAVLM_SR)
        inputs = self.feature_extractor(wav, sampling_rate=WAVLM_SR, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        emb = self.model(**inputs).embeddings  # (1, D)
        return F.normalize(emb.float(), dim=-1).squeeze(0).cpu()
