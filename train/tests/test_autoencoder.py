"""Unit tests for audio autoencoder, discriminators, training, checkpoints, and HiFi-TTS prep."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from ktts.data.hifitts import inspect_hifitts, prepare_hifitts
from ktts.data.prepare import PrepareConfig
from ktts.models import (
    AudioAutoencoder,
    AutoencoderConfig,
    MultiDiscriminator,
    MultiResolutionMelLoss,
    kl_divergence_loss,
)
from ktts.training.checkpoint import CheckpointManager
from ktts.training.train_autoencoder import (
    _select_balanced_records,
    crop_disc_pair,
    export_encoder_checkpoint,
    load_ae_checkpoint,
    load_autoencoder_from_checkpoint,
    load_encoder_from_checkpoint,
    make_warmup_cosine_scheduler,
    save_ae_checkpoint,
    train_autoencoder,
    train_step_autoencoder,
)


def _tiny_cfg(latent_rate_hz: float = 12.5) -> AutoencoderConfig:
    return AutoencoderConfig(
        latent_rate_hz=latent_rate_hz,
        latent_dim=8,
        encoder_dim=32,
        encoder_intermediate_dim=64,
        encoder_blocks_per_stage=1,
        decoder_dim=32,
        decoder_intermediate_dim=64,
        decoder_num_layers=2,
    )


@pytest.mark.parametrize(
    ("latent_rate_hz", "expected_frame_size"),
    [(12.5, 1920), (25.0, 960)],
)
def test_latent_frame_count_and_exact_output_length(
    latent_rate_hz: float,
    expected_frame_size: int,
) -> None:
    ae = AudioAutoencoder(_tiny_cfg(latent_rate_hz))
    ae.eval()
    length = expected_frame_size * 5
    wav = torch.randn(2, length)

    mean, logvar = ae.encode(wav)
    assert ae.frame_size == expected_frame_size
    assert mean.shape == (2, 8, length // expected_frame_size)
    assert logvar.shape == (2, 8, length // expected_frame_size)

    recon = ae.decode(mean)
    assert recon.shape == (2, length)

    # Arbitrary non-multiple length via reconstruct wrapper
    arb_len = expected_frame_size * 3 + 371
    wav_arb = torch.randn(arb_len)
    recon_arb, mean_arb, _ = ae.reconstruct(wav_arb, sample=False)
    assert recon_arb.shape == (arb_len,)
    assert mean_arb.shape == (1, 8, math.ceil(arb_len / expected_frame_size))


def test_kl_zero_at_standard_normal() -> None:
    mean = torch.zeros(2, 64, 20)
    logvar = torch.zeros(2, 64, 20)
    kl = kl_divergence_loss(mean, logvar)
    assert float(kl.item()) == pytest.approx(0.0, abs=1e-7)


def test_two_training_steps_before_and_after_disc_start() -> None:
    torch.manual_seed(0)
    ae = AudioAutoencoder(_tiny_cfg(12.5))
    disc = MultiDiscriminator(
        periods=(2, 3),
        resolutions=((512, 128, 512),),
        mrd_channels=8,
    )
    mel_loss_fn = MultiResolutionMelLoss(configs=((512, 128, 512, 32),))
    opt_g = torch.optim.AdamW(ae.parameters(), lr=2e-4, betas=(0.8, 0.9))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(0.8, 0.9))

    wav = torch.randn(2, 1920 * 4)

    # Step 0: before disc_start_step=1 (no discriminator update)
    m0 = train_step_autoencoder(
        ae,
        disc,
        mel_loss_fn,
        opt_g,
        opt_d,
        wav,
        step=0,
        disc_start_step=1,
    )
    assert m0["loss_d_total"] == 0.0
    assert m0["loss_gan_mpd"] == 0.0
    assert all(math.isfinite(v) for v in m0.values())

    # Step 1: at disc_start_step=1 (GAN active)
    m1 = train_step_autoencoder(
        ae,
        disc,
        mel_loss_fn,
        opt_g,
        opt_d,
        wav,
        step=1,
        disc_start_step=1,
    )
    assert m1["loss_d_total"] > 0.0
    assert all(math.isfinite(v) for v in m1.values())


def test_checkpoint_save_and_resume_preserves_step_and_weights(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfg(25.0)
    ae = AudioAutoencoder(cfg)
    disc = MultiDiscriminator(
        periods=(2, 3),
        resolutions=((512, 128, 512),),
        mrd_channels=8,
    )
    opt_g = torch.optim.AdamW(ae.parameters(), lr=2e-4, betas=(0.8, 0.9))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(0.8, 0.9))
    sched_g = make_warmup_cosine_scheduler(opt_g, warmup_steps=5, max_steps=20)
    sched_d = make_warmup_cosine_scheduler(opt_d, warmup_steps=5, max_steps=20)
    mel_loss_fn = MultiResolutionMelLoss(configs=((512, 128, 512, 32),))

    wav = torch.randn(2, 960 * 4)
    train_step_autoencoder(ae, disc, mel_loss_fn, opt_g, opt_d, wav, step=1, disc_start_step=1)
    sched_g.step()
    sched_d.step()

    mgr = CheckpointManager(tmp_path / "ckpts", keep_last=2)
    ckpt_path = save_ae_checkpoint(
        mgr, ae, disc, opt_g, opt_d, sched_g, sched_d, step=42, best_metric=1.23, is_best=True
    )

    ae2 = AudioAutoencoder(cfg)
    disc2 = MultiDiscriminator(
        periods=(2, 3),
        resolutions=((512, 128, 512),),
        mrd_channels=8,
    )
    opt_g2 = torch.optim.AdamW(ae2.parameters(), lr=2e-4, betas=(0.8, 0.9))
    opt_d2 = torch.optim.AdamW(disc2.parameters(), lr=2e-4, betas=(0.8, 0.9))
    sched_g2 = make_warmup_cosine_scheduler(opt_g2, warmup_steps=5, max_steps=20)
    sched_d2 = make_warmup_cosine_scheduler(opt_d2, warmup_steps=5, max_steps=20)

    loaded_step, best_metric = load_ae_checkpoint(
        mgr, ae2, disc2, opt_g2, opt_d2, sched_g2, sched_d2
    )
    assert loaded_step == 42
    assert best_metric == pytest.approx(1.23)

    for p1, p2 in zip(ae.parameters(), ae2.parameters(), strict=True):
        assert torch.equal(p1, p2)
    for p1, p2 in zip(disc.parameters(), disc2.parameters(), strict=True):
        assert torch.equal(p1, p2)

    # Also test inference loader
    ae_inf, inf_step = load_autoencoder_from_checkpoint(ckpt_path)
    assert inf_step == 42
    for p1, p2 in zip(ae.parameters(), ae_inf.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_prepare_hifitts_synthetic(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw" / "hifitts" / "hi_fi_tts_v0"
    audio_dir = raw_root / "audio" / "92" / "book1"
    audio_dir.mkdir(parents=True)

    sr = 44100
    t = np.linspace(0.0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    short_tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * t[: int(sr * 0.1)])

    train_flac = audio_dir / "utt01.flac"
    short_flac = audio_dir / "utt02_short.flac"
    dev_flac = audio_dir / "utt03_dev.flac"
    test_flac = audio_dir / "utt04_test.flac"
    other_flac = audio_dir / "utt05_other.flac"

    sf.write(str(train_flac), tone, sr)
    sf.write(str(short_flac), short_tone, sr)
    sf.write(str(dev_flac), tone, sr)
    sf.write(str(test_flac), tone, sr)
    sf.write(str(other_flac), tone, sr)

    def _write_mf(name: str, rows: list[dict[str, object]]) -> None:
        with (raw_root / name).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")

    _write_mf(
        "92_manifest_clean_train.json",
        [
            {
                "audio_filepath": "audio/92/book1/utt01.flac",
                "text": "Hello, World! 123",
                "duration": 1.2,
            },
            {
                "audio_filepath": "audio/92/book1/utt02_short.flac",
                "text": "Too short.",
                "duration": 0.1,
            },
        ],
    )
    _write_mf(
        "92_manifest_clean_dev.json",
        [
            {
                "audio_filepath": "audio/92/book1/utt03_dev.flac",
                "text": "Dev utterance.",
                "duration": 1.2,
            }
        ],
    )
    _write_mf(
        "92_manifest_clean_test.json",
        [
            {
                "audio_filepath": "audio/92/book1/utt04_test.flac",
                "text": "Test utterance.",
                "duration": 1.2,
            }
        ],
    )
    _write_mf(
        "92_manifest_other_train.json",
        [
            {
                "audio_filepath": "audio/92/book1/utt05_other.flac",
                "text": "Other subset should be ignored.",
                "duration": 1.2,
            }
        ],
    )

    info = inspect_hifitts(tmp_path / "raw" / "hifitts")
    assert set(info["subsets"].keys()) == {"clean", "other"}
    assert info["subsets"]["clean"]["entries"] == 4
    assert info["subsets"]["other"]["entries"] == 1

    processed_dir = tmp_path / "processed" / "hifitts"
    manifests_dir = tmp_path / "manifests" / "hifitts"
    summary = prepare_hifitts(
        raw_dir=tmp_path / "raw" / "hifitts",
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        rel_base=tmp_path,
        config=PrepareConfig(),
        workers=1,
        show_progress=False,
    )

    assert summary["raw_entries"] == 4
    assert summary["kept_entries"] == 3
    assert summary["dropped_entries"] == 1
    assert summary["dropped_by_reason"] == {"too_short": 1}
    assert not (manifests_dir / "alphabet.json").exists()

    train_lines = (manifests_dir / "all" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(train_lines) == 1
    rec = json.loads(train_lines[0])
    assert rec["text"] == "Hello, World! 123"
    assert rec["sample_rate"] == 24000
    assert (tmp_path / rec["audio_path"]).exists()


def test_select_balanced_records_across_speakers() -> None:
    records = (
        [{"utt_id": f"6097_{i}", "speaker": "6097"} for i in range(10)]
        + [{"utt_id": f"9017_{i}", "speaker": "9017"} for i in range(10)]
        + [{"utt_id": f"92_{i}", "speaker": "92"} for i in range(10)]
    )
    selected = _select_balanced_records(records, limit=8)
    assert len(selected) == 8
    counts: dict[str, int] = {}
    for rec in selected:
        counts[rec["speaker"]] = counts.get(rec["speaker"], 0) + 1
    assert counts == {"6097": 3, "9017": 3, "92": 2}


def test_crop_disc_pair_aligned_and_noop() -> None:
    torch.manual_seed(123)
    batch_size, total_len, crop_len = 8, 1000, 256
    base = torch.arange(total_len, dtype=torch.float32).unsqueeze(0).repeat(batch_size, 1)
    real = base + torch.arange(batch_size, dtype=torch.float32).unsqueeze(1) * 10000.0
    fake = real * 2.0 + 0.5

    # None or >= total_len returns inputs without cropping
    r_none, f_none = crop_disc_pair(real, fake, None)
    assert r_none.shape == real.shape and torch.equal(r_none, real)
    assert f_none.shape == fake.shape and torch.equal(f_none, fake)

    r_full, f_full = crop_disc_pair(real, fake, total_len)
    assert r_full.shape == real.shape and torch.equal(r_full, real)
    assert f_full.shape == fake.shape and torch.equal(f_full, fake)

    # Cropped windows have expected length and identical per-item offsets for real and fake
    r_crop, f_crop = crop_disc_pair(real, fake, crop_len)
    assert r_crop.shape == (batch_size, crop_len)
    assert f_crop.shape == (batch_size, crop_len)
    assert torch.equal(f_crop, r_crop * 2.0 + 0.5)

    starts: list[int] = []
    for b in range(batch_size):
        start = int(r_crop[b, 0].item() - b * 10000.0)
        assert 0 <= start <= total_len - crop_len
        assert torch.equal(r_crop[b], real[b, start : start + crop_len])
        assert torch.equal(f_crop[b], fake[b, start : start + crop_len])
        starts.append(start)
    assert len(set(starts)) > 1


def test_training_step_after_disc_start_with_disc_crop() -> None:
    torch.manual_seed(0)
    ae = AudioAutoencoder(_tiny_cfg(12.5))
    disc = MultiDiscriminator(
        periods=(2, 3),
        resolutions=((512, 128, 512),),
        mrd_channels=8,
    )
    mel_loss_fn = MultiResolutionMelLoss(configs=((512, 128, 512, 32),))
    opt_g = torch.optim.AdamW(ae.parameters(), lr=2e-4, betas=(0.8, 0.9))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(0.8, 0.9))

    wav = torch.randn(2, 1920 * 4)
    crop_len = 2048

    seen_mpd_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    orig_mpd_forward = disc.mpd.forward

    def _spy_mpd(y: torch.Tensor, y_hat: torch.Tensor):
        seen_mpd_inputs.append((y.detach().clone(), y_hat.detach().clone()))
        return orig_mpd_forward(y, y_hat)

    disc.mpd.forward = _spy_mpd  # type: ignore[method-assign]

    metrics = train_step_autoencoder(
        ae,
        disc,
        mel_loss_fn,
        opt_g,
        opt_d,
        wav,
        step=1,
        disc_start_step=1,
        disc_segment_samples=crop_len,
    )
    assert metrics["loss_d_total"] > 0.0
    assert all(math.isfinite(v) for v in metrics.values())

    # Discriminator step and generator step saw the exact same cropped windows
    assert len(seen_mpd_inputs) == 2
    (r_d, f_d), (r_g, f_g) = seen_mpd_inputs
    assert r_d.shape == (2, crop_len)
    assert f_d.shape == (2, crop_len)
    assert torch.equal(r_d, r_g)
    assert torch.equal(f_d, f_g)


def test_freeze_encoder_keeps_encoder_weights_and_updates_decoder() -> None:
    torch.manual_seed(11)
    ae = AudioAutoencoder(_tiny_cfg(25.0))
    disc = MultiDiscriminator(
        periods=(2, 3),
        resolutions=((512, 128, 512),),
        mrd_channels=8,
    )
    mel_loss_fn = MultiResolutionMelLoss(configs=((512, 128, 512, 32),))
    opt_g = torch.optim.AdamW(ae.parameters(), lr=2e-4, betas=(0.8, 0.9), weight_decay=0.01)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4, betas=(0.8, 0.9), weight_decay=0.01)

    enc_before = [p.detach().clone() for p in ae.encoder.parameters()]
    dec_before = [p.detach().clone() for p in ae.decoder.parameters()]

    wav = torch.randn(2, 960 * 4)
    for step in (0, 1):
        metrics = train_step_autoencoder(
            ae,
            disc,
            mel_loss_fn,
            opt_g,
            opt_d,
            wav,
            step=step,
            disc_start_step=1,
            freeze_encoder=True,
        )
        assert all(math.isfinite(v) for v in metrics.values())

    for p_before, p_after in zip(enc_before, ae.encoder.parameters(), strict=True):
        assert not p_after.requires_grad
        assert p_after.grad is None
        assert torch.equal(p_before, p_after)

    assert any(
        not torch.equal(p_before, p_after)
        for p_before, p_after in zip(dec_before, ae.decoder.parameters(), strict=True)
    )


def test_freeze_encoder_checkpoint_and_resume_preserves_frozen_step(tmp_path: Path) -> None:
    sr = 24000
    wav_path = tmp_path / "utt.wav"
    t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    sf.write(str(wav_path), 0.2 * np.sin(2.0 * np.pi * 440.0 * t), sr)

    mf_path = tmp_path / "train.jsonl"
    rec = {
        "utt_id": "u1",
        "speaker": "F1",
        "audio_path": str(wav_path),
        "text": "а",
        "sample_rate": sr,
        "num_samples": len(t),
    }
    mf_path.write_text("\n".join(json.dumps(rec) for _ in range(4)) + "\n", encoding="utf-8")

    def _cfg(max_steps: int, freeze_encoder: bool) -> dict[str, object]:
        return {
            "model": {
                "sample_rate": sr,
                "n_fft": 960,
                "hop_length": 240,
                "win_length": 960,
                "n_mels": 100,
                "latent_rate_hz": 25.0,
                "latent_dim": 8,
                "encoder_dim": 16,
                "encoder_intermediate_dim": 32,
                "encoder_blocks_per_stage": 1,
                "decoder_dim": 16,
                "decoder_intermediate_dim": 32,
                "decoder_num_layers": 1,
            },
            "data": {
                "train_manifests": [str(mf_path)],
                "val_manifests": {},
                "segment_samples": 960 * 4,
                "batch_size": 2,
                "num_workers": 0,
            },
            "loss": {
                "disc_start_step": 100,
                "mel_weight": 45.0,
                "kl_weight": 1e-3,
            },
            "training": {
                "seed": 42,
                "max_steps": max_steps,
                "warmup_steps": 1,
                "lr": 2e-4,
                "betas": [0.8, 0.9],
                "bf16": False,
                "log_interval": 10,
                "val_interval": 0,
                "checkpoint_interval": 1,
                "keep_last_checkpoints": 2,
                "freeze_encoder": freeze_encoder,
            },
        }

    run_dir = tmp_path / "run"

    # 1. Train 2 steps unfrozen
    train_autoencoder(_cfg(max_steps=2, freeze_encoder=False), run_dir=run_dir, device_str="cpu")
    ckpt_step2 = torch.load(
        run_dir / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False
    )
    assert ckpt_step2["step"] == 2
    assert ckpt_step2["extra"]["encoder_frozen"] is False
    assert ckpt_step2["extra"]["encoder_frozen_since_step"] is None
    enc_step2 = {k: v.clone() for k, v in ckpt_step2["model"].items() if k.startswith("encoder.")}

    # 2. Resume with freeze_encoder=True to step 4
    train_autoencoder(
        _cfg(max_steps=4, freeze_encoder=True), run_dir=run_dir, resume=True, device_str="cpu"
    )
    ckpt_step4 = torch.load(
        run_dir / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False
    )
    assert ckpt_step4["step"] == 4
    assert ckpt_step4["extra"]["encoder_frozen"] is True
    assert ckpt_step4["extra"]["encoder_frozen_since_step"] == 2
    for k, v in enc_step2.items():
        assert torch.equal(v, ckpt_step4["model"][k])

    # 3. Resume again with freeze_encoder=True to step 6 -> keeps original frozen_since_step=2
    train_autoencoder(
        _cfg(max_steps=6, freeze_encoder=True), run_dir=run_dir, resume=True, device_str="cpu"
    )
    ckpt_step6 = torch.load(
        run_dir / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False
    )
    assert ckpt_step6["step"] == 6
    assert ckpt_step6["extra"]["encoder_frozen"] is True
    assert ckpt_step6["extra"]["encoder_frozen_since_step"] == 2
    for k, v in enc_step2.items():
        assert torch.equal(v, ckpt_step6["model"][k])

    # 4. Resume unfrozen works cleanly too
    train_autoencoder(
        _cfg(max_steps=7, freeze_encoder=False), run_dir=run_dir, resume=True, device_str="cpu"
    )
    ckpt_step7 = torch.load(
        run_dir / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False
    )
    assert ckpt_step7["step"] == 7
    assert ckpt_step7["extra"]["encoder_frozen"] is False
    assert ckpt_step7["extra"]["encoder_frozen_since_step"] is None


def test_export_and_load_encoder_matches_full_autoencoder(tmp_path: Path) -> None:
    torch.manual_seed(99)
    cfg = _tiny_cfg(25.0)
    ae = AudioAutoencoder(cfg)
    ae.eval()
    disc = MultiDiscriminator(
        periods=(2, 3),
        resolutions=((512, 128, 512),),
        mrd_channels=8,
    )
    opt_g = torch.optim.AdamW(ae.parameters(), lr=2e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=2e-4)
    sched_g = make_warmup_cosine_scheduler(opt_g, warmup_steps=5, max_steps=20)
    sched_d = make_warmup_cosine_scheduler(opt_d, warmup_steps=5, max_steps=20)

    mgr = CheckpointManager(tmp_path / "ckpts")
    ckpt_path = save_ae_checkpoint(
        mgr,
        ae,
        disc,
        opt_g,
        opt_d,
        sched_g,
        sched_d,
        step=120,
        encoder_frozen=True,
        encoder_frozen_since_step=80,
    )

    out_path = tmp_path / "exported_encoder.pt"
    info = export_encoder_checkpoint(ckpt_path, out_path)
    assert info["step"] == 120
    assert info["encoder_frozen"] is True
    assert info["encoder_frozen_since_step"] == 80
    assert out_path.exists()

    encoder, meta = load_encoder_from_checkpoint(out_path)
    assert meta["step"] == 120
    assert meta["encoder_frozen"] is True
    assert meta["encoder_frozen_since_step"] == 80

    wav = torch.randn(2, 960 * 5)
    with torch.no_grad():
        mean_full, logvar_full = ae.encode(wav)
        mean_exp, logvar_exp = encoder(wav)
    assert torch.equal(mean_full, mean_exp)
    assert torch.equal(logvar_full, logvar_exp)
