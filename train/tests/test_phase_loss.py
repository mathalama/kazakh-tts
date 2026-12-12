"""Tests for APNet phase losses, ISTFT head spec output, WSD in AE, LSC, and resume."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ktts.models.autoencoder import AudioAutoencoder, AutoencoderConfig, ISTFTHead
from ktts.models.discriminators import MultiDiscriminator
from ktts.models.losses import APNetPhaseLoss, MultiResolutionMelLoss, anti_wrap
from ktts.training.train_autoencoder import (
    build_ae_scheduler,
    make_warmup_cosine_scheduler,
    train_autoencoder,
    train_step_autoencoder,
)

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _tiny_ae_cfg() -> AutoencoderConfig:
    return AutoencoderConfig(
        latent_rate_hz=25.0,
        latent_dim=8,
        encoder_dim=16,
        encoder_intermediate_dim=32,
        encoder_blocks_per_stage=1,
        decoder_dim=16,
        decoder_intermediate_dim=32,
        decoder_num_layers=1,
        decoder_mag_clamp=1000.0,
    )


def test_anti_wrap_periodic_and_bounded() -> None:
    x = torch.linspace(-10.0 * math.pi, 10.0 * math.pi, 1001, dtype=torch.float64)
    y = anti_wrap(x)
    assert torch.all(y >= 0.0)
    assert torch.all(y <= math.pi + 1e-12)

    for k in (-3, -1, 1, 2, 5):
        y_shift = anti_wrap(x + 2.0 * math.pi * k)
        assert torch.allclose(y, y_shift, atol=1e-10)


def test_phase_loss_zero_on_exact_phase_and_silence() -> None:
    sr = 24000
    n_samples = 960 * 8
    t = torch.arange(n_samples, dtype=torch.float32) / sr
    wav = (
        0.3 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.1 * torch.cos(2.0 * math.pi * 880.0 * t)
    ).unsqueeze(0)

    loss_fn = APNetPhaseLoss(n_fft=960, hop_length=240, win_length=960)
    spec = torch.stft(
        wav,
        n_fft=960,
        hop_length=240,
        win_length=960,
        window=loss_fn.window,
        center=True,
        return_complex=True,
    )
    ref_phase = torch.angle(spec)

    # Exact phase -> all 3 losses == 0
    ip, gd, iaf = loss_fn(ref_phase, wav)
    assert float(ip.item()) < 1e-6
    assert float(gd.item()) < 1e-6
    assert float(iaf.item()) < 1e-6

    # Shifted by 2*pi -> still 0
    ip2, gd2, iaf2 = loss_fn(ref_phase + 2.0 * math.pi, wav)
    assert float(ip2.item()) < 1e-5
    assert float(gd2.item()) < 1e-5
    assert float(iaf2.item()) < 1e-5

    # Silence -> weight 0 -> all 3 losses == 0
    silent = torch.zeros_like(wav)
    rand_phase = torch.randn_like(ref_phase)
    ip_s, gd_s, iaf_s = loss_fn(rand_phase, silent)
    assert float(ip_s.item()) == 0.0
    assert float(gd_s.item()) == 0.0
    assert float(iaf_s.item()) == 0.0


def test_istft_head_roundtrip_and_frame_alignment() -> None:
    sr = 24000
    n_samples = 960 * 10  # 40 frames at 100 Hz -> 41 STFT frames
    t = torch.arange(n_samples, dtype=torch.float32) / sr
    wav = (
        0.25 * torch.sin(2.0 * math.pi * 180.0 * t)
        + 0.15 * torch.sin(2.0 * math.pi * 650.0 * t)
        + 0.08 * torch.sin(2.0 * math.pi * 1900.0 * t)
    ).unsqueeze(0)

    head = ISTFTHead(dim=16, n_fft=960, hop_length=240, win_length=960, mag_clamp=1000.0)
    spec = torch.stft(
        wav,
        n_fft=960,
        hop_length=240,
        win_length=960,
        window=head.window,
        center=True,
        return_complex=True,
    )
    assert spec.shape[-1] == n_samples // 240 + 1

    # Roundtrip STFT -> ISTFT via head parameters ≈ identity
    recon = torch.istft(
        spec,
        n_fft=head.n_fft,
        hop_length=head.hop_length,
        win_length=head.win_length,
        window=head.window,
        center=True,
        length=n_samples,
    )
    assert torch.allclose(recon, wav, atol=1e-5)

    # Feed a consistent multi-tone spectrogram through ISTFTHead (identity out_proj)
    # and verify head phase aligns with STFT(output) at lag 0 and degrades at lag ±1.
    n_freqs = head.n_fft // 2 + 1
    head_id = ISTFTHead(
        dim=2 * n_freqs, n_fft=960, hop_length=240, win_length=960, mag_clamp=1000.0
    )
    with torch.no_grad():
        head_id.out_proj.weight.copy_(torch.eye(2 * n_freqs))
        head_id.out_proj.bias.zero_()
    log_mag_in = torch.log(spec.abs().clamp_min(1e-6))
    phase_in = torch.angle(spec)
    # Drop the last frame because ISTFTHead replicates the last frame by 1
    feat = torch.cat([log_mag_in[..., :-1], phase_in[..., :-1]], dim=1)
    wav_fwd = head_id(feat)
    wav_spec, out_log_mag, pred_phase = head_id.forward_with_spec(feat)
    assert torch.allclose(wav_fwd, wav_spec, atol=1e-6)
    assert pred_phase.shape == spec.shape
    assert out_log_mag.shape == spec.shape

    spec_out = torch.stft(
        wav_spec,
        n_fft=960,
        hop_length=240,
        win_length=960,
        window=head_id.window,
        center=True,
        return_complex=True,
    )
    mag_out = spec_out.abs()
    ph_out = torch.angle(spec_out)
    loud = mag_out > mag_out.amax() * 0.1

    def _circ_corr(p1: torch.Tensor, p2: torch.Tensor, mask: torch.Tensor) -> float:
        return float(torch.cos(p1[mask] - p2[mask]).mean().item())

    corr_0 = _circ_corr(pred_phase[..., 1:-2], ph_out[..., 1:-2], loud[..., 1:-2])
    corr_m1 = _circ_corr(pred_phase[..., :-3], ph_out[..., 1:-2], loud[..., 1:-2])
    corr_p1 = _circ_corr(pred_phase[..., 2:-1], ph_out[..., 1:-2], loud[..., 1:-2])
    assert corr_0 > 0.99
    assert corr_0 > corr_m1 + 0.2
    assert corr_0 > corr_p1 + 0.2


def test_zero_phase_weights_step_is_bit_for_bit_identical() -> None:
    cfg = _tiny_ae_cfg()
    torch.manual_seed(123)
    ae1 = AudioAutoencoder(cfg)
    disc1 = MultiDiscriminator(use_complex_stft=False)
    ae2 = copy.deepcopy(ae1)
    disc2 = copy.deepcopy(disc1)

    mel_fn = MultiResolutionMelLoss(sample_rate=cfg.sample_rate)
    phase_fn = APNetPhaseLoss(n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length)

    opt_g1 = torch.optim.AdamW(ae1.parameters(), lr=1e-4)
    opt_d1 = torch.optim.AdamW(disc1.parameters(), lr=1e-4)
    opt_g2 = torch.optim.AdamW(ae2.parameters(), lr=1e-4)
    opt_d2 = torch.optim.AdamW(disc2.parameters(), lr=1e-4)

    wav = torch.randn(2, 960 * 4)

    torch.manual_seed(999)
    m1 = train_step_autoencoder(ae1, disc1, mel_fn, opt_g1, opt_d1, wav, step=0, disc_start_step=10)
    torch.manual_seed(999)
    m2 = train_step_autoencoder(
        ae2,
        disc2,
        mel_fn,
        opt_g2,
        opt_d2,
        wav,
        step=0,
        disc_start_step=10,
        phase_loss_fn=phase_fn,
        phase_ip_weight=0.0,
        phase_gd_weight=0.0,
        phase_iaf_weight=0.0,
    )
    assert m1["loss_g_total"] == m2["loss_g_total"]
    assert m2["loss_phase_ip"] == 0.0
    for p1, p2 in zip(ae1.parameters(), ae2.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_cosine_lr_schedule_bit_for_bit_identical() -> None:
    p1 = torch.nn.Parameter(torch.zeros(1))
    p2 = torch.nn.Parameter(torch.zeros(1))
    opt1 = torch.optim.AdamW([p1], lr=2e-4)
    opt2 = torch.optim.AdamW([p2], lr=2e-4)

    s1 = make_warmup_cosine_scheduler(opt1, warmup_steps=5, max_steps=20, min_lr_ratio=0.05)
    s2 = build_ae_scheduler(opt2, "cosine", warmup_steps=5, max_steps=20, min_lr_ratio=0.05)

    for _ in range(25):
        assert opt1.param_groups[0]["lr"] == opt2.param_groups[0]["lr"]
        s1.step()
        s2.step()


def test_lsc_and_check_decoder_metrics() -> None:
    from check_decoder import (
        compute_band_energy_db,
        compute_lsc,
        compute_periodicity_and_vuv,
    )

    sr = 24000
    t = torch.arange(sr, dtype=torch.float32) / sr
    wav = 0.3 * torch.sin(2.0 * math.pi * 200.0 * t)
    assert compute_lsc(wav, wav) == 0.0
    assert compute_lsc(wav, wav * 0.5) > 0.4

    # 11.5 kHz tone has almost all energy in 11-12 kHz band (~0 dB)
    hf_tone = 0.3 * torch.sin(2.0 * math.pi * 11500.0 * t)
    assert compute_band_energy_db(hf_tone, sr) > -1.0
    assert compute_band_energy_db(wav, sr) < -40.0

    # Identical signal -> periodicity RMSE == 0 and V/UV F1 == 1
    rmse, f1 = compute_periodicity_and_vuv(wav, wav, sr)
    assert rmse == 0.0
    assert f1 == 1.0


def test_ae_resume_phase_loss_and_wsd_matches_continuous(tmp_path: Path) -> None:
    sr = 24000
    seg = 960 * 4
    wav_path = tmp_path / "u1.wav"
    t = np.arange(seg * 2, dtype=np.float32) / sr
    sf.write(str(wav_path), 0.2 * np.sin(2.0 * np.pi * 250.0 * t), sr)
    mf = tmp_path / "train.jsonl"
    mf.write_text(
        json.dumps(
            {
                "utt_id": "u1",
                "speaker": "F1",
                "audio_path": str(wav_path),
                "text": "а",
                "sample_rate": sr,
                "num_samples": seg * 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def _make_cfg(max_steps: int) -> dict:
        return {
            "model": {
                "latent_rate_hz": 25.0,
                "latent_dim": 8,
                "encoder_dim": 16,
                "encoder_intermediate_dim": 32,
                "encoder_blocks_per_stage": 1,
                "decoder_dim": 16,
                "decoder_intermediate_dim": 32,
                "decoder_num_layers": 1,
            },
            "discriminators": {"use_complex_stft": False},
            "data": {
                "train_manifests": [str(mf)],
                "val_manifests": {},
                "segment_samples": seg,
                "batch_size": 1,
                "num_workers": 0,
            },
            "loss": {
                "mel_weight": 45.0,
                "gan_weight": 1.0,
                "fm_weight": 1.0,
                "mrd_weight": 0.1,
                "kl_weight": 0.001,
                "phase_ip_weight": 1.0,
                "phase_gd_weight": 2.0,
                "phase_iaf_weight": 2.0,
                "phase_start_step": 0,
                "disc_start_step": 100,
            },
            "training": {
                "max_steps": max_steps,
                "lr_schedule": "wsd",
                "decay_steps": 2,
                "lr": 1.4e-4,
                "warmup_steps": 1,
                "bf16": False,
                "seed": 42,
                "log_interval": 1,
                "val_interval": 0,
                "checkpoint_interval": 2,
            },
        }

    # Continuous run for 3 steps (warmup=1, decay_steps=1 -> decay at step 2; steps 0..1 constant)
    cfg_cont = _make_cfg(3)
    cfg_cont["training"]["decay_steps"] = 1
    res_cont = train_autoencoder(cfg_cont, run_dir=tmp_path / "cont", device_str="cpu")

    # Split run: 2 steps (constant phase), then resume to step 3 (decay phase)
    run_split = tmp_path / "split"
    cfg1 = _make_cfg(2)
    cfg1["training"]["decay_steps"] = 0
    train_autoencoder(cfg1, run_dir=run_split, device_str="cpu")

    cfg2 = _make_cfg(3)
    cfg2["training"]["decay_steps"] = 1
    res_resumed = train_autoencoder(cfg2, run_dir=run_split, resume=True, device_str="cpu")

    for k in ("loss_g_total", "loss_phase_ip", "loss_phase_gd", "loss_phase_iaf"):
        assert math.isclose(
            res_cont["last_metrics"][k],
            res_resumed["last_metrics"][k],
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
