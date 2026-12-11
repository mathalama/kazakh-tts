"""Audio reconstruction metrics: multi-res STFT, mel-distance, PESQ, STOI/eSTOI, SI-SDR."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio
from pesq import PesqError
from pesq import pesq as pesq_score
from pystoi import stoi as stoi_score
from tqdm import tqdm

from ktts.data.prepare import resample_audio

PESQ_SR = 16000
STFT_CONFIGS: tuple[tuple[int, int, int], ...] = (
    (512, 128, 512),
    (1024, 256, 1024),
    (2048, 512, 2048),
)


@dataclass(frozen=True)
class AudioMetrics:
    mr_stft: float
    mel_l1: float
    pesq_wb: float | None
    stoi: float | None
    estoi: float | None
    si_sdr_db: float


def _align_pair(ref: np.ndarray, est: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if ref.ndim > 1:
        ref = ref.mean(axis=1)
    if est.ndim > 1:
        est = est.mean(axis=1)
    n = min(len(ref), len(est))
    return ref[:n].astype(np.float32, copy=False), est[:n].astype(np.float32, copy=False)


def multi_res_stft_distance(
    ref: torch.Tensor,
    est: torch.Tensor,
    configs: Sequence[tuple[int, int, int]] = STFT_CONFIGS,
    eps: float = 1e-7,
) -> float:
    """Compute mean spectral convergence + log magnitude L1 across STFT resolutions."""
    if ref.ndim == 1:
        ref = ref.unsqueeze(0)
        est = est.unsqueeze(0)

    total = 0.0
    used = 0
    for n_fft, hop_length, win_length in configs:
        if ref.shape[-1] < n_fft:
            continue
        window = torch.hann_window(win_length, device=ref.device, dtype=ref.dtype)
        ref_stft = torch.stft(
            ref,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            return_complex=True,
        )
        est_stft = torch.stft(
            est,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            return_complex=True,
        )
        ref_mag = torch.abs(ref_stft)
        est_mag = torch.abs(est_stft)

        sc = (
            torch.linalg.norm(ref_mag - est_mag, ord="fro", dim=(-2, -1))
            / (torch.linalg.norm(ref_mag, ord="fro", dim=(-2, -1)) + eps)
        ).mean()
        log_mag = torch.mean(torch.abs(torch.log(ref_mag + eps) - torch.log(est_mag + eps)))
        total += float((sc + log_mag).item())
        used += 1

    return total / max(used, 1)


def mel_distance(
    ref: torch.Tensor,
    est: torch.Tensor,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    eps: float = 1e-5,
) -> float:
    """Log-mel spectrogram L1 distance."""
    if ref.ndim == 1:
        ref = ref.unsqueeze(0)
        est = est.unsqueeze(0)
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=0.0,
        f_max=sample_rate / 2.0,
        power=1.0,
    ).to(ref.device)
    ref_mel = torch.log(torch.clamp(mel_tf(ref), min=eps))
    est_mel = torch.log(torch.clamp(mel_tf(est), min=eps))
    return float(torch.mean(torch.abs(ref_mel - est_mel)).item())


def si_sdr(ref: np.ndarray, est: np.ndarray, eps: float = 1e-8) -> float:
    """Scale-invariant signal-to-distortion ratio in dB."""
    ref_d = ref.astype(np.float64) - np.mean(ref)
    est_d = est.astype(np.float64) - np.mean(est)
    ref_energy = float(np.dot(ref_d, ref_d)) + eps
    proj = (float(np.dot(est_d, ref_d)) / ref_energy) * ref_d
    noise = est_d - proj
    ratio = (float(np.dot(proj, proj)) + eps) / (float(np.dot(noise, noise)) + eps)
    return float(10.0 * np.log10(ratio))


def compute_audio_metrics(
    ref: np.ndarray,
    est: np.ndarray,
    sample_rate: int,
) -> AudioMetrics:
    """Compute all reconstruction metrics for a pair of mono waveforms."""
    ref, est = _align_pair(ref, est)
    if ref.size == 0:
        raise ValueError("Empty waveform pair")

    ref_t = torch.from_numpy(np.ascontiguousarray(ref))
    est_t = torch.from_numpy(np.ascontiguousarray(est))

    mr_stft = multi_res_stft_distance(ref_t, est_t)
    mel_l1 = mel_distance(ref_t, est_t, sample_rate=sample_rate)
    sisdr = si_sdr(ref, est)

    ref_16k = resample_audio(ref, sample_rate, PESQ_SR) if sample_rate != PESQ_SR else ref
    est_16k = resample_audio(est, sample_rate, PESQ_SR) if sample_rate != PESQ_SR else est
    ref_16k, est_16k = _align_pair(ref_16k, est_16k)

    pesq_val: float | None
    try:
        pesq_val = float(pesq_score(PESQ_SR, ref_16k, est_16k, "wb"))
    except (PesqError, ValueError, RuntimeError):
        pesq_val = None

    stoi_val: float | None
    estoi_val: float | None
    try:
        stoi_val = float(stoi_score(ref_16k, est_16k, PESQ_SR, extended=False))
        estoi_val = float(stoi_score(ref_16k, est_16k, PESQ_SR, extended=True))
    except (ValueError, RuntimeError):
        stoi_val = None
        estoi_val = None

    return AudioMetrics(
        mr_stft=mr_stft,
        mel_l1=mel_l1,
        pesq_wb=pesq_val,
        stoi=stoi_val,
        estoi=estoi_val,
        si_sdr_db=sisdr,
    )


def evaluate_wav_pair(ref_path: Path, est_path: Path) -> AudioMetrics:
    """Load two wav files (resampling est to ref_sr if needed) and compute metrics."""
    ref, ref_sr = sf.read(str(ref_path), dtype="float32", always_2d=False)
    est, est_sr = sf.read(str(est_path), dtype="float32", always_2d=False)
    if ref.ndim > 1:
        ref = ref.mean(axis=1)
    if est.ndim > 1:
        est = est.mean(axis=1)
    if est_sr != ref_sr:
        est = resample_audio(est, est_sr, ref_sr)
    return compute_audio_metrics(ref, est, sample_rate=ref_sr)


def evaluate_directories(
    ref_dir: Path,
    est_dir: Path,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Evaluate all matching .wav files between ref_dir and est_dir."""
    ref_map = {p.name: p for p in ref_dir.glob("*.wav")}
    est_map = {p.name: p for p in est_dir.glob("*.wav")}
    common = sorted(set(ref_map) & set(est_map))
    if not common:
        raise FileNotFoundError(f"No matching .wav files between {ref_dir} and {est_dir}")

    per_file: list[dict[str, Any]] = []
    it = tqdm(common, desc="Evaluating audio") if show_progress else common
    for name in it:
        m = evaluate_wav_pair(ref_map[name], est_map[name])
        row = {"file": name, **asdict(m)}
        per_file.append(row)

    def _mean(key: str) -> float | None:
        vals = [r[key] for r in per_file if r[key] is not None]
        return round(float(np.mean(vals)), 6) if vals else None

    summary = {
        "num_files": len(per_file),
        "mean": {
            "mr_stft": _mean("mr_stft"),
            "mel_l1": _mean("mel_l1"),
            "pesq_wb": _mean("pesq_wb"),
            "stoi": _mean("stoi"),
            "estoi": _mean("estoi"),
            "si_sdr_db": _mean("si_sdr_db"),
        },
        "files": per_file,
    }
    return summary


def save_audio_report(report: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def pause_noise(
    wav: np.ndarray,
    sr: int,
    *,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
    rel_threshold_db: float = 35.0,
    eps: float = 1e-12,
) -> dict[str, float | None]:
    """Measure pause-frame noise level in 0-1, 1-4, 4-12 kHz bands and spectral flatness."""
    x = np.asarray(wav, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)

    win_len = max(1, int(round(win_ms * 1e-3 * sr)))
    hop_len = max(1, int(round(hop_ms * 1e-3 * sr)))
    if len(x) < win_len:
        return {
            "pause_frac": 0.0,
            "band_0_1k_db": None,
            "band_1_4k_db": None,
            "band_4_12k_db": None,
            "spectral_flatness": None,
        }

    n_frames = 1 + (len(x) - win_len) // hop_len
    starts = np.arange(n_frames) * hop_len
    idx = starts[:, None] + np.arange(win_len)[None, :]
    frames = x[idx]

    frame_power = np.mean(frames * frames, axis=1)
    frame_db = 10.0 * np.log10(np.maximum(frame_power, eps))
    p95_db = float(np.percentile(frame_db, 95))
    pause_mask = frame_db < (p95_db - rel_threshold_db)
    pause_frac = float(np.mean(pause_mask))

    if not np.any(pause_mask):
        return {
            "pause_frac": 0.0,
            "band_0_1k_db": None,
            "band_1_4k_db": None,
            "band_4_12k_db": None,
            "spectral_flatness": None,
        }

    p_frames = frames[pause_mask]
    window = np.hanning(win_len) if win_len > 1 else np.ones(1, dtype=np.float64)
    spec = np.fft.rfft(p_frames * window[None, :], axis=1)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr))

    bin_weights = np.full(spec.shape[1], 2.0, dtype=np.float64)
    bin_weights[0] = 1.0
    if win_len % 2 == 0:
        bin_weights[-1] = 1.0
    denom = float(win_len) * float(np.sum(window * window))
    bin_power = (np.abs(spec) ** 2) * (bin_weights[None, :] / max(denom, eps))

    def _band_db(f_lo: float, f_hi: float, inclusive_hi: bool = False) -> float | None:
        if inclusive_hi:
            mask = (freqs >= f_lo) & (freqs <= f_hi)
        else:
            mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            return None
        band_pow = np.sum(bin_power[:, mask], axis=1)
        return float(10.0 * np.log10(max(float(np.mean(band_pow)), eps)))

    psd = np.maximum(bin_power, eps)
    flatness = np.exp(np.mean(np.log(psd), axis=1)) / np.mean(psd, axis=1)

    return {
        "pause_frac": pause_frac,
        "band_0_1k_db": _band_db(0.0, 1000.0),
        "band_1_4k_db": _band_db(1000.0, 4000.0),
        "band_4_12k_db": _band_db(4000.0, 12000.0, inclusive_hi=True),
        "spectral_flatness": float(np.mean(flatness)),
    }


def pause_noise_file(wav_path: Path) -> dict[str, float | None]:
    wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    return pause_noise(wav, int(sr))
