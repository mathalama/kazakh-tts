"""Tests for CER normalization/computation, audio reconstruction metrics, and sample collection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from ktts.eval.audio_metrics import (
    compute_audio_metrics,
    evaluate_directories,
    evaluate_wav_pair,
    pause_noise,
)
from ktts.eval.audit import audit_waveform, make_blind_ab, score_blind_ab, summarize_audit_rows
from ktts.eval.cer import compute_cer, normalize_for_cer
from ktts.eval.samples import collect_samples, pairs_from_directories


def _make_speech_like(sr: int = 24000, dur: float = 1.5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    # Multi-harmonic modulated signal so PESQ/STOI behave cleanly
    env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.0 * t))
    sig = (
        0.3 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.1 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.02 * rng.standard_normal(len(t))
    )
    return (sig * env).astype(np.float32)


def test_cer_normalization_and_metric() -> None:
    assert normalize_for_cer("  Сәлем,  ӘЛЕМ! ") == "сәлем әлем"
    assert compute_cer(["Сәлем, әлем!"], ["сәлем әлем"]) == 0.0
    cer = compute_cer(["қазақстан"], ["қазақста"])
    assert 0.1 < cer < 0.15


def test_audio_metrics_identical_vs_noisy(tmp_path: Path) -> None:
    sr = 24000
    ref = _make_speech_like(sr=sr, seed=1)
    rng = np.random.default_rng(2)
    noisy = (ref + 0.08 * rng.standard_normal(len(ref))).astype(np.float32)

    m_same = compute_audio_metrics(ref, ref.copy(), sample_rate=sr)
    m_noisy = compute_audio_metrics(ref, noisy, sample_rate=sr)

    assert m_same.mr_stft < 1e-4
    assert m_same.mel_l1 < 1e-4
    assert m_same.si_sdr_db > 50.0
    assert m_noisy.mr_stft > m_same.mr_stft
    assert m_noisy.mel_l1 > m_same.mel_l1
    assert m_noisy.si_sdr_db < m_same.si_sdr_db
    if m_same.stoi is not None and m_noisy.stoi is not None:
        assert m_same.stoi >= m_noisy.stoi

    ref_dir = tmp_path / "ref"
    est_dir = tmp_path / "est"
    ref_dir.mkdir()
    est_dir.mkdir()
    sf.write(str(ref_dir / "a.wav"), ref, sr)
    sf.write(str(est_dir / "a.wav"), noisy, sr)

    pair_m = evaluate_wav_pair(ref_dir / "a.wav", est_dir / "a.wav")
    assert pair_m.mr_stft > 0.0

    dir_report = evaluate_directories(ref_dir, est_dir, show_progress=False)
    assert dir_report["num_files"] == 1
    assert dir_report["mean"]["mr_stft"] is not None


def test_collect_samples(tmp_path: Path) -> None:
    sr = 24000
    ref_dir = tmp_path / "ref"
    est_dir = tmp_path / "est"
    ref_dir.mkdir()
    est_dir.mkdir()
    wav = _make_speech_like(sr=sr, dur=0.5)
    for name in ("u1.wav", "u2.wav", "u3.wav"):
        sf.write(str(ref_dir / name), wav, sr)
        sf.write(str(est_dir / name), wav * 0.9, sr)

    pairs = pairs_from_directories(ref_dir, est_dir)
    out_dir = collect_samples(pairs, tmp_path / "listening", limit=2)
    assert (out_dir / "001_u1_ref.wav").exists()
    assert (out_dir / "001_u1_est.wav").exists()
    assert (out_dir / "002_u2_ref.wav").exists()
    assert not (out_dir / "003_u3_ref.wav").exists()
    assert (out_dir / "index.json").exists()
    assert (out_dir / "index.md").exists()


def test_audit_waveform_metrics() -> None:
    sr = 24000
    lead = np.zeros(int(sr * 0.2), dtype=np.float32)
    trail = np.zeros(int(sr * 0.3), dtype=np.float32)
    t = np.arange(int(sr * 1.0), dtype=np.float32) / sr
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav = np.concatenate([lead, tone, trail])

    res = audit_waveform(wav, sr)
    assert -6.5 < res.peak_dbfs < -5.5
    assert res.clip_frac == 0.0
    assert res.snr_db > 40.0
    assert 150.0 <= res.lead_silence_ms <= 230.0
    assert 250.0 <= res.trail_silence_ms <= 330.0

    clipped = np.full(sr // 2, 1.0, dtype=np.float32)
    res_clip = audit_waveform(clipped, sr)
    assert res_clip.clip_frac == 1.0
    assert abs(res_clip.peak_dbfs) < 1e-4

    summary = summarize_audit_rows(
        [
            {"utt_id": "u1", "speaker": "F1", "snr_db": 30.0, "trail_silence_ms": 50.0},
            {"utt_id": "u2", "speaker": "F1", "snr_db": 40.0, "trail_silence_ms": 0.0},
        ],
        ["snr_db", "trail_silence_ms"],
    )
    assert summary["all"]["count"] == 2
    assert summary["by_speaker"]["F1"]["snr_db"]["mean"] == 35.0
    assert summary["by_speaker"]["F1"]["zero_trail_silence_count"] == 1


def test_blind_ab_make_and_score_known_p(tmp_path: Path) -> None:
    sr = 24000
    a_dir = tmp_path / "sys_a"
    b_dir = tmp_path / "sys_b"
    ref_dir = tmp_path / "ref"
    ab_dir = tmp_path / "ab"
    for d in (a_dir, b_dir, ref_dir):
        d.mkdir()

    wav = _make_speech_like(sr=sr, dur=0.2)
    for i in range(10):
        name = f"u{i:02d}.wav"
        sf.write(str(a_dir / name), wav * 0.9, sr)
        sf.write(str(b_dir / name), wav * 0.8, sr)
        sf.write(str(ref_dir / name), wav, sr)

    key = make_blind_ab(a_dir, b_dir, ab_dir, ref_dir=ref_dir, seed=7)
    assert len(key["trials"]) == 10
    assert (ab_dir / ".key.json").exists()
    assert (ab_dir / "answers.txt").exists()
    assert (ab_dir / "trial_01" / "ref.wav").exists()

    # Fill answers so A wins 9 out of 10 -> two-sided binomial p = 2 * (1 + 10) / 1024 = 0.021484375
    lines = ["# answers"]
    for idx, t in enumerate(key["trials"]):
        target = "A" if idx < 9 else "B"
        pick = "1" if t["1"] == target else "2"
        lines.append(f"{t['trial']}\t{pick}")
    (ab_dir / "answers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    scored = score_blind_ab(ab_dir)
    assert scored["answered"] == 10
    assert scored["wins_a"] == 9
    assert scored["wins_b"] == 1
    assert abs(scored["p_value"] - (22.0 / 1024.0)) < 1e-12


def test_pause_noise_white_noise_and_pure_sine() -> None:
    sr = 24000
    # 1. Pure sine wave without noise -> no pause frames
    t_sine = np.arange(int(sr * 1.0), dtype=np.float32) / sr
    sine = (0.5 * np.sin(2.0 * np.pi * 440.0 * t_sine)).astype(np.float32)
    res_sine = pause_noise(sine, sr)
    assert res_sine["pause_frac"] == 0.0
    assert res_sine["band_0_1k_db"] is None
    assert res_sine["band_1_4k_db"] is None
    assert res_sine["band_4_12k_db"] is None
    assert res_sine["spectral_flatness"] is None

    # 2. Loud tone (0.5 s) + silence with white noise at -50 dBFS (2.0 s)
    rng = np.random.default_rng(123)
    noise_db = -50.0
    sigma = 10.0 ** (noise_db / 20.0)
    loud = (0.5 * np.sin(2.0 * np.pi * 440.0 * np.arange(int(sr * 0.5)) / sr)).astype(np.float32)
    quiet = (sigma * rng.standard_normal(int(sr * 2.0))).astype(np.float32)
    wav = np.concatenate([loud, quiet])

    res = pause_noise(wav, sr)
    assert 0.7 < float(res["pause_frac"]) < 0.85
    # Expected band power for white noise spread across 0..12 kHz:
    # 0-1 kHz = 1/12, 1-4 kHz = 3/12, 4-12 kHz = 8/12 of total sigma^2
    exp_0_1 = noise_db + 10.0 * np.log10(1.0 / 12.0)
    exp_1_4 = noise_db + 10.0 * np.log10(3.0 / 12.0)
    exp_4_12 = noise_db + 10.0 * np.log10(8.0 / 12.0)
    assert abs(float(res["band_0_1k_db"]) - exp_0_1) < 1.0
    assert abs(float(res["band_1_4k_db"]) - exp_1_4) < 1.0
    assert abs(float(res["band_4_12k_db"]) - exp_4_12) < 1.0
    assert 0.4 < float(res["spectral_flatness"]) <= 1.0
