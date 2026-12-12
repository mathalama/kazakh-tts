"""Training loop for the VAE + GAN audio autoencoder."""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader

from ktts.data.dataset import AudioSegmentDataset, load_manifest
from ktts.models.autoencoder import AudioAutoencoder, AudioEncoder, AutoencoderConfig
from ktts.models.discriminators import MultiDiscriminator
from ktts.models.losses import (
    APNetPhaseLoss,
    MultiResolutionMelLoss,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
    kl_divergence_loss,
)
from ktts.training.checkpoint import CheckpointManager
from ktts.training.logging import ExperimentLogger
from ktts.training.schedule import make_wsd_scheduler


def load_yaml_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def build_autoencoder_config(model_cfg: dict[str, Any]) -> AutoencoderConfig:
    return AutoencoderConfig(
        sample_rate=int(model_cfg.get("sample_rate", 24000)),
        n_fft=int(model_cfg.get("n_fft", 960)),
        hop_length=int(model_cfg.get("hop_length", 240)),
        win_length=int(model_cfg.get("win_length", 960)),
        n_mels=int(model_cfg.get("n_mels", 100)),
        f_min=float(model_cfg.get("f_min", 0.0)),
        f_max=float(model_cfg.get("f_max", 12000.0)),
        latent_rate_hz=float(model_cfg.get("latent_rate_hz", 12.5)),
        latent_dim=int(model_cfg.get("latent_dim", 64)),
        encoder_dim=int(model_cfg.get("encoder_dim", 512)),
        encoder_intermediate_dim=int(model_cfg.get("encoder_intermediate_dim", 1536)),
        encoder_blocks_per_stage=int(model_cfg.get("encoder_blocks_per_stage", 2)),
        decoder_dim=int(model_cfg.get("decoder_dim", 512)),
        decoder_intermediate_dim=int(model_cfg.get("decoder_intermediate_dim", 1536)),
        decoder_num_layers=int(model_cfg.get("decoder_num_layers", 8)),
        decoder_istft_impl=str(model_cfg.get("decoder_istft_impl", "torch")),
        decoder_mag_clamp=float(model_cfg.get("decoder_mag_clamp", 100.0)),
    )


def make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup for warmup_steps followed by cosine decay to max_steps."""
    warmup = max(0, int(warmup_steps))
    total = max(1, int(max_steps))

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if step >= total:
            return min_lr_ratio
        progress = float(step - warmup) / float(max(1, total - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_ae_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_schedule: str,
    warmup_steps: int,
    max_steps: int,
    decay_steps: int = 0,
    min_lr_ratio: float = 0.0,
    start_step: int = 0,
    base_lr: float | None = None,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Build cosine or WSD scheduler for autoencoder training."""
    if lr_schedule == "cosine":
        return make_warmup_cosine_scheduler(
            optimizer, warmup_steps=warmup_steps, max_steps=max_steps, min_lr_ratio=min_lr_ratio
        )
    if lr_schedule == "wsd":
        if base_lr is not None:
            for pg in optimizer.param_groups:
                pg["lr"] = base_lr
                pg["initial_lr"] = base_lr
        elif start_step > 0:
            for pg in optimizer.param_groups:
                pg.setdefault("initial_lr", pg["lr"])
        return make_wsd_scheduler(
            optimizer,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            decay_steps=decay_steps,
            min_lr_ratio=min_lr_ratio,
            last_epoch=int(start_step) - 1,
        )
    raise ValueError(f"Unknown lr_schedule: {lr_schedule!r} (expected 'cosine' or 'wsd')")


def _resolve_path(path_str: str | Path, data_root: Path | None) -> Path:
    p = Path(path_str).expanduser()
    if p.is_absolute():
        return p
    if data_root is not None:
        return data_root / p
    return p


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_balanced_records(
    records: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Select up to `limit` records distributed evenly across speakers."""
    if limit <= 0 or not records:
        return []
    by_speaker: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        spk = str(rec.get("speaker", ""))
        by_speaker.setdefault(spk, []).append(rec)

    selected: list[dict[str, Any]] = []
    speakers = list(by_speaker.keys())
    idx = 0
    while len(selected) < limit:
        added = False
        for spk in speakers:
            bucket = by_speaker[spk]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        idx += 1
    return selected


def _load_fixed_val_items(
    val_manifests: dict[str, str],
    samples_per_manifest: int,
    data_root: Path | None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for name, rel_path in val_manifests.items():
        mf_path = _resolve_path(rel_path, data_root)
        if not mf_path.exists():
            continue
        records = _select_balanced_records(load_manifest(mf_path), samples_per_manifest)
        for rec in records:
            audio_p = _resolve_path(rec["audio_path"], data_root)
            wav, sr = sf.read(str(audio_p), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            items.append(
                {
                    "group": name,
                    "utt_id": rec["utt_id"],
                    "wav": torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
                    "sample_rate": int(sr),
                }
            )
    return items


def crop_disc_pair(
    real: torch.Tensor,
    fake: torch.Tensor,
    segment_samples: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract a random aligned window per batch item for discriminator inputs."""
    if segment_samples is None:
        return real, fake
    if segment_samples <= 0:
        raise ValueError(f"disc_segment_samples must be positive, got {segment_samples}")
    total_len = real.shape[-1]
    if segment_samples >= total_len:
        return real, fake

    batch_size = real.shape[0]
    max_offset = total_len - segment_samples
    offsets = torch.randint(0, max_offset + 1, (batch_size,), device=real.device)
    idx = offsets.unsqueeze(1) + torch.arange(segment_samples, device=real.device).unsqueeze(0)
    return torch.gather(real, 1, idx), torch.gather(fake, 1, idx)


def train_step_autoencoder(
    autoencoder: AudioAutoencoder,
    discriminator: MultiDiscriminator,
    mel_loss_fn: MultiResolutionMelLoss,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    wav: torch.Tensor,
    step: int,
    *,
    disc_start_step: int = 5000,
    disc_segment_samples: int | None = None,
    mel_weight: float = 45.0,
    gan_weight: float = 1.0,
    fm_weight: float = 1.0,
    mrd_weight: float = 0.1,
    complex_stft_weight: float | None = None,
    kl_weight: float = 1e-3,
    phase_loss_fn: APNetPhaseLoss | None = None,
    phase_ip_weight: float = 0.0,
    phase_gd_weight: float = 0.0,
    phase_iaf_weight: float = 0.0,
    phase_start_step: int = 0,
    grad_clip_gen: float = 1000.0,
    grad_clip_disc: float = 10.0,
    use_bf16: bool = False,
    freeze_encoder: bool = False,
) -> dict[str, float]:
    """Run one generator (+ optional discriminator) optimization step."""
    device_type = wav.device.type
    amp_enabled = bool(use_bf16 and device_type == "cuda")
    use_disc = step >= disc_start_step
    use_cstft = discriminator.complex_stft is not None
    cstft_w = mrd_weight if complex_stft_weight is None else float(complex_stft_weight)
    use_phase = (
        phase_loss_fn is not None
        and step >= phase_start_step
        and (phase_ip_weight > 0.0 or phase_gd_weight > 0.0 or phase_iaf_weight > 0.0)
    )

    if freeze_encoder:
        autoencoder.encoder.requires_grad_(False)

    # Forward generator
    pred_phase: torch.Tensor | None = None
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
        if use_phase:
            if freeze_encoder:
                with torch.no_grad():
                    mean, logvar = autoencoder.encode(wav)
            else:
                mean, logvar = autoencoder.encode(wav)
            z = autoencoder.reparameterize(mean, logvar)
            recon, _, pred_phase = autoencoder.decode(z, return_spec=True)
        elif freeze_encoder:
            with torch.no_grad():
                mean, logvar = autoencoder.encode(wav)
            z = autoencoder.reparameterize(mean, logvar)
            recon = autoencoder.decode(z)
        else:
            recon, mean, logvar = autoencoder(wav)

    wav_d, recon_d = crop_disc_pair(wav, recon, disc_segment_samples) if use_disc else (wav, recon)

    # 1. Discriminator update
    loss_d_mpd_val = 0.0
    loss_d_mrd_val = 0.0
    loss_d_cstft_val = 0.0
    loss_d_total_val = 0.0
    grad_norm_d = 0.0
    if use_disc:
        opt_d.zero_grad(set_to_none=True)
        recon_d_det = recon_d.detach()
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            mpd_r, mpd_g, _, _ = discriminator.mpd(wav_d, recon_d_det)
            mrd_r, mrd_g, _, _ = discriminator.mrd(wav_d, recon_d_det)
            loss_d_mpd = hinge_discriminator_loss(mpd_r, mpd_g)
            loss_d_mrd = hinge_discriminator_loss(mrd_r, mrd_g)
            loss_d = loss_d_mpd + mrd_weight * loss_d_mrd
            if use_cstft and discriminator.complex_stft is not None:
                cstft_r, cstft_g, _, _ = discriminator.complex_stft(wav_d, recon_d_det)
                loss_d_cstft = hinge_discriminator_loss(cstft_r, cstft_g)
                loss_d = loss_d + cstft_w * loss_d_cstft
                loss_d_cstft_val = float(loss_d_cstft.item())
        loss_d.backward()
        grad_norm_d = float(
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip_disc).item()
        )
        opt_d.step()
        loss_d_mpd_val = float(loss_d_mpd.item())
        loss_d_mrd_val = float(loss_d_mrd.item())
        loss_d_total_val = float(loss_d.item())

    # 2. Generator update
    opt_g.zero_grad(set_to_none=True)
    mel_loss = mel_loss_fn(recon, wav)
    kl_loss = kl_divergence_loss(mean.float(), logvar.float())

    loss_gan_mpd_val = 0.0
    loss_gan_mrd_val = 0.0
    loss_gan_cstft_val = 0.0
    loss_fm_mpd_val = 0.0
    loss_fm_mrd_val = 0.0
    loss_fm_cstft_val = 0.0

    if use_disc:
        for p in discriminator.parameters():
            p.requires_grad_(False)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            _, mpd_g, mpd_rf, mpd_gf = discriminator.mpd(wav_d, recon_d)
            _, mrd_g, mrd_rf, mrd_gf = discriminator.mrd(wav_d, recon_d)
            loss_gan_mpd = hinge_generator_loss(mpd_g)
            loss_gan_mrd = hinge_generator_loss(mrd_g)
            loss_fm_mpd = feature_matching_loss(mpd_rf, mpd_gf)
            loss_fm_mrd = feature_matching_loss(mrd_rf, mrd_gf)
            loss_gan_total = loss_gan_mpd + mrd_weight * loss_gan_mrd
            loss_fm_total = loss_fm_mpd + mrd_weight * loss_fm_mrd
            if use_cstft and discriminator.complex_stft is not None:
                _, cstft_g, cstft_rf, cstft_gf = discriminator.complex_stft(wav_d, recon_d)
                loss_gan_cstft = hinge_generator_loss(cstft_g)
                loss_fm_cstft = feature_matching_loss(cstft_rf, cstft_gf)
                loss_gan_total = loss_gan_total + cstft_w * loss_gan_cstft
                loss_fm_total = loss_fm_total + cstft_w * loss_fm_cstft
                loss_gan_cstft_val = float(loss_gan_cstft.item())
                loss_fm_cstft_val = float(loss_fm_cstft.item())
        for p in discriminator.parameters():
            p.requires_grad_(True)

        loss_g = (
            mel_weight * mel_loss
            + kl_weight * kl_loss
            + gan_weight * loss_gan_total
            + fm_weight * loss_fm_total
        )
        loss_gan_mpd_val = float(loss_gan_mpd.item())
        loss_gan_mrd_val = float(loss_gan_mrd.item())
        loss_fm_mpd_val = float(loss_fm_mpd.item())
        loss_fm_mrd_val = float(loss_fm_mrd.item())
    else:
        loss_g = mel_weight * mel_loss + kl_weight * kl_loss

    loss_phase_ip_val = 0.0
    loss_phase_gd_val = 0.0
    loss_phase_iaf_val = 0.0
    if use_phase and phase_loss_fn is not None and pred_phase is not None:
        loss_phase_ip, loss_phase_gd, loss_phase_iaf = phase_loss_fn(pred_phase, wav)
        loss_g = (
            loss_g
            + phase_ip_weight * loss_phase_ip
            + phase_gd_weight * loss_phase_gd
            + phase_iaf_weight * loss_phase_iaf
        )
        loss_phase_ip_val = float(loss_phase_ip.item())
        loss_phase_gd_val = float(loss_phase_gd.item())
        loss_phase_iaf_val = float(loss_phase_iaf.item())

    loss_g.backward()
    grad_norm_g = float(
        torch.nn.utils.clip_grad_norm_(autoencoder.parameters(), grad_clip_gen).item()
    )
    opt_g.step()

    return {
        "loss_g_total": float(loss_g.item()),
        "loss_mel": float(mel_loss.item()),
        "loss_kl": float(kl_loss.item()),
        "loss_phase_ip": loss_phase_ip_val,
        "loss_phase_gd": loss_phase_gd_val,
        "loss_phase_iaf": loss_phase_iaf_val,
        "loss_gan_mpd": loss_gan_mpd_val,
        "loss_gan_mrd": loss_gan_mrd_val,
        "loss_gan_cstft": loss_gan_cstft_val,
        "loss_fm_mpd": loss_fm_mpd_val,
        "loss_fm_mrd": loss_fm_mrd_val,
        "loss_fm_cstft": loss_fm_cstft_val,
        "loss_d_total": loss_d_total_val,
        "loss_d_mpd": loss_d_mpd_val,
        "loss_d_mrd": loss_d_mrd_val,
        "loss_d_cstft": loss_d_cstft_val,
        "grad_norm_g": grad_norm_g,
        "grad_norm_d": grad_norm_d,
    }


@torch.inference_mode()
def run_validation(
    autoencoder: AudioAutoencoder,
    mel_loss_fn: MultiResolutionMelLoss,
    val_items: list[dict[str, Any]],
    device: torch.device,
    logger: ExperimentLogger,
    step: int,
    log_originals: bool = False,
) -> dict[str, float]:
    """Validate on full utterances and log scalars + audio to TensorBoard."""
    if not val_items:
        return {}
    was_training = autoencoder.training
    autoencoder.eval()

    mel_vals: list[float] = []
    kl_vals: list[float] = []
    by_group: dict[str, list[float]] = {}

    for item in val_items:
        wav = item["wav"].to(device)
        recon, mean, logvar = autoencoder.reconstruct(wav, sample=False)
        mel = float(mel_loss_fn(recon.unsqueeze(0), wav.unsqueeze(0)).item())
        kl = float(kl_divergence_loss(mean.float(), logvar.float()).item())
        mel_vals.append(mel)
        kl_vals.append(kl)
        by_group.setdefault(item["group"], []).append(mel)

        tag_base = f"val_audio/{item['group']}/{item['utt_id']}"
        if log_originals:
            logger.log_audio(f"{tag_base}_orig", wav, item["sample_rate"], step=0)
        logger.log_audio(f"{tag_base}_recon", recon, item["sample_rate"], step=step)

    if was_training:
        autoencoder.train()

    metrics: dict[str, float] = {
        "mel_l1": float(np.mean(mel_vals)),
        "kl": float(np.mean(kl_vals)),
    }
    for group, vals in by_group.items():
        metrics[f"{group}_mel_l1"] = float(np.mean(vals))
    logger.log_scalars(metrics, step=step, prefix="val")
    logger.flush()
    return metrics


def save_ae_checkpoint(
    ckpt_mgr: CheckpointManager,
    autoencoder: AudioAutoencoder,
    discriminator: MultiDiscriminator,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    sched_g: Any,
    sched_d: Any,
    step: int,
    best_metric: float | None = None,
    is_best: bool = False,
    encoder_frozen: bool = False,
    encoder_frozen_since_step: int | None = None,
) -> Path:
    extra = {
        "model_config": asdict(autoencoder.cfg),
        "discriminator": discriminator.state_dict(),
        "opt_disc": opt_d.state_dict(),
        "sched_disc": sched_d.state_dict(),
        "encoder_frozen": bool(encoder_frozen),
        "encoder_frozen_since_step": (
            int(encoder_frozen_since_step) if encoder_frozen_since_step is not None else None
        ),
    }
    return ckpt_mgr.save(
        model=autoencoder,
        step=step,
        optimizer=opt_g,
        scheduler=sched_g,
        best_metric=best_metric,
        is_best=is_best,
        extra=extra,
    )


def load_ae_checkpoint(
    ckpt_mgr: CheckpointManager,
    autoencoder: AudioAutoencoder,
    discriminator: MultiDiscriminator | None = None,
    opt_g: torch.optim.Optimizer | None = None,
    opt_d: torch.optim.Optimizer | None = None,
    sched_g: Any | None = None,
    sched_d: Any | None = None,
    path: Path | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
    extra_out: dict[str, Any] | None = None,
) -> tuple[int, float | None]:
    state = ckpt_mgr.load(
        model=autoencoder,
        path=path,
        optimizer=opt_g,
        scheduler=sched_g,
        map_location=map_location,
        restore_rng=restore_rng,
    )
    if state.step > 0:
        if discriminator is not None and "discriminator" in state.extra:
            discriminator.load_state_dict(state.extra["discriminator"])
        if opt_d is not None and "opt_disc" in state.extra:
            opt_d.load_state_dict(state.extra["opt_disc"])
        if sched_d is not None and "sched_disc" in state.extra:
            sched_d.load_state_dict(state.extra["sched_disc"])
    if extra_out is not None:
        extra_out.clear()
        extra_out.update(state.extra)
    return state.step, state.best_metric


def export_encoder_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Extract only the encoder weights, model config, and freeze metadata from a checkpoint."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    extra = payload.get("extra", {})
    if "model_config" not in extra:
        raise ValueError(f"Checkpoint {checkpoint_path} does not contain extra.model_config")
    model_state = payload.get("model", {})
    encoder_state = {
        k.removeprefix("encoder."): v for k, v in model_state.items() if k.startswith("encoder.")
    }
    if not encoder_state:
        raise ValueError(f"Checkpoint {checkpoint_path} does not contain encoder.* weights")

    step = int(payload.get("step", 0))
    encoder_frozen = bool(extra.get("encoder_frozen", False))
    frozen_since = extra.get("encoder_frozen_since_step")
    if frozen_since is not None:
        frozen_since = int(frozen_since)

    export_payload = {
        "encoder": encoder_state,
        "model_config": extra["model_config"],
        "step": step,
        "encoder_frozen": encoder_frozen,
        "encoder_frozen_since_step": frozen_since,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(export_payload, tmp_path)
    tmp_path.replace(output_path)

    return {
        "output_path": str(output_path),
        "step": step,
        "encoder_frozen": encoder_frozen,
        "encoder_frozen_since_step": frozen_since,
        "num_tensors": len(encoder_state),
    }


def load_encoder_from_checkpoint(
    encoder_path: Path,
    device: str | torch.device = "cpu",
) -> tuple[AudioEncoder, dict[str, Any]]:
    """Load an exported AudioEncoder checkpoint for inference."""
    payload = torch.load(encoder_path, map_location=device, weights_only=False)
    if "encoder" not in payload or "model_config" not in payload:
        raise ValueError(f"Exported encoder {encoder_path} missing 'encoder' or 'model_config'")
    cfg = build_autoencoder_config(payload["model_config"])
    encoder = AudioEncoder(cfg).to(device)
    encoder.load_state_dict(payload["encoder"])
    encoder.eval()
    meta = {
        "step": int(payload.get("step", 0)),
        "encoder_frozen": bool(payload.get("encoder_frozen", False)),
        "encoder_frozen_since_step": payload.get("encoder_frozen_since_step"),
        "model_config": payload["model_config"],
    }
    return encoder, meta


def init_ae_from_checkpoint(
    checkpoint_path: Path,
    autoencoder: AudioAutoencoder,
    discriminator: MultiDiscriminator,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    sched_g: Any | None = None,
    sched_d: Any | None = None,
    map_location: str | torch.device = "cpu",
    extra_out: dict[str, Any] | None = None,
) -> int:
    """Initialize generator, MPD/MRD, optimizer states, and step from an existing checkpoint.

    If `discriminator.complex_stft` is enabled and absent from the checkpoint, its weights and
    optimizer state start fresh while MPD/MRD and generator states are preserved.
    """
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    autoencoder.load_state_dict(payload["model"])
    if "optimizer" in payload:
        opt_g.load_state_dict(payload["optimizer"])
    if sched_g is not None and "scheduler" in payload:
        sched_g.load_state_dict(payload["scheduler"])

    extra = dict(payload.get("extra", {}))
    disc_sd = extra.get("discriminator", {})
    if disc_sd:
        mpd_sd = {k.removeprefix("mpd."): v for k, v in disc_sd.items() if k.startswith("mpd.")}
        mrd_sd = {k.removeprefix("mrd."): v for k, v in disc_sd.items() if k.startswith("mrd.")}
        discriminator.mpd.load_state_dict(mpd_sd)
        discriminator.mrd.load_state_dict(mrd_sd)
        if discriminator.complex_stft is not None:
            cstft_sd = {
                k.removeprefix("complex_stft."): v
                for k, v in disc_sd.items()
                if k.startswith("complex_stft.")
            }
            if cstft_sd:
                discriminator.complex_stft.load_state_dict(cstft_sd)

    old_opt_d_sd = extra.get("opt_disc")
    if old_opt_d_sd:
        old_groups = old_opt_d_sd.get("param_groups", [])
        old_ids = [pid for g in old_groups for pid in g["params"]]
        all_disc_params = list(discriminator.parameters())
        mpd_mrd_params = list(discriminator.mpd.parameters()) + list(discriminator.mrd.parameters())

        if len(old_ids) == len(all_disc_params):
            opt_d.load_state_dict(old_opt_d_sd)
        elif len(old_ids) == len(mpd_mrd_params):
            old_state = old_opt_d_sd.get("state", {})
            for param, old_id in zip(mpd_mrd_params, old_ids, strict=True):
                st = old_state.get(old_id)
                if st is None:
                    continue
                restored: dict[str, Any] = {}
                for k, v in st.items():
                    if isinstance(v, torch.Tensor):
                        if v.ndim == 0:
                            restored[k] = v.detach().clone()
                        else:
                            if v.shape != param.shape:
                                raise ValueError(
                                    f"opt_disc state shape mismatch for {k}: "
                                    f"{v.shape} vs {param.shape}"
                                )
                            restored[k] = (
                                v.detach().to(device=param.device, dtype=param.dtype).clone()
                            )
                    else:
                        restored[k] = v
                opt_d.state[param] = restored
            if old_groups:
                opt_d.param_groups[0]["lr"] = old_groups[0]["lr"]
        else:
            raise ValueError(
                f"Cannot map opt_disc ({len(old_ids)} params) to discriminator "
                f"(mpd+mrd={len(mpd_mrd_params)}, total={len(all_disc_params)})"
            )

    if sched_d is not None and "sched_disc" in extra:
        sched_d.load_state_dict(extra["sched_disc"])

    if extra_out is not None:
        extra_out.clear()
        extra_out.update(extra)
    return int(payload.get("step", 0))


def load_autoencoder_from_checkpoint(
    checkpoint_path: Path,
    device: str | torch.device = "cpu",
    *,
    istft_impl: str | None = None,
    mag_clamp: float | None = None,
) -> tuple[AudioAutoencoder, int]:
    """Load an AudioAutoencoder for inference/evaluation from a saved checkpoint."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    extra = payload.get("extra", {})
    if "model_config" not in extra:
        raise ValueError(f"Checkpoint {checkpoint_path} does not contain extra.model_config")
    model_cfg = dict(extra["model_config"])
    if istft_impl is not None:
        model_cfg["decoder_istft_impl"] = istft_impl
    if mag_clamp is not None:
        model_cfg["decoder_mag_clamp"] = mag_clamp
    cfg = build_autoencoder_config(model_cfg)
    model = AudioAutoencoder(cfg).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, int(payload.get("step", 0))


def train_autoencoder(
    config: dict[str, Any],
    run_dir: Path,
    data_root: Path | None = None,
    resume: bool = False,
    init_from: Path | None = None,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Full autoencoder training entry point."""
    if resume and init_from is not None:
        raise ValueError("Cannot use both resume=True and init_from")

    train_cfg = config["training"]
    data_cfg = config["data"]
    loss_cfg = config["loss"]
    disc_cfg = config.get("discriminators", {})
    model_cfg = build_autoencoder_config(config["model"])

    _seed_everything(int(train_cfg.get("seed", 42)))

    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    use_bf16 = bool(
        train_cfg.get("bf16", True) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    )

    segment_samples = int(data_cfg.get("segment_samples", 38400))
    if segment_samples % model_cfg.frame_size != 0:
        raise ValueError(
            f"segment_samples ({segment_samples}) must be divisible by "
            f"frame_size ({model_cfg.frame_size})"
        )

    datasets = [
        AudioSegmentDataset(
            manifest_path=_resolve_path(mf, data_root),
            segment_samples=segment_samples,
            data_root=data_root,
            random_crop=True,
        )
        for mf in data_cfg["train_manifests"]
    ]
    train_ds: Any = ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]
    batch_size = int(data_cfg.get("batch_size", 16))
    num_workers = int(data_cfg.get("num_workers", 4))

    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )

    val_items = _load_fixed_val_items(
        val_manifests=data_cfg.get("val_manifests", {}),
        samples_per_manifest=int(data_cfg.get("val_samples_per_manifest", 8)),
        data_root=data_root,
    )

    use_complex_stft = bool(disc_cfg.get("use_complex_stft", False))
    autoencoder = AudioAutoencoder(model_cfg).to(device)
    discriminator = MultiDiscriminator(use_complex_stft=use_complex_stft).to(device)
    mel_loss_fn = MultiResolutionMelLoss(
        sample_rate=model_cfg.sample_rate,
        f_min=model_cfg.f_min,
        f_max=model_cfg.f_max,
    ).to(device)
    phase_loss_fn = APNetPhaseLoss(
        n_fft=model_cfg.n_fft,
        hop_length=model_cfg.hop_length,
        win_length=model_cfg.win_length,
    ).to(device)

    lr = float(train_cfg.get("lr", 2e-4))
    betas = tuple(float(b) for b in train_cfg.get("betas", [0.8, 0.9]))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    max_steps = int(train_cfg.get("max_steps", 300000))
    warmup_steps = int(train_cfg.get("warmup_steps", 1000))
    lr_schedule = str(train_cfg.get("lr_schedule", "cosine"))
    default_decay = int(round(0.1 * max_steps)) if lr_schedule == "wsd" else 0
    decay_steps = int(train_cfg.get("decay_steps", default_decay))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.0))

    opt_g = torch.optim.AdamW(
        autoencoder.parameters(), lr=lr, betas=betas, weight_decay=weight_decay
    )
    opt_d = torch.optim.AdamW(
        discriminator.parameters(), lr=lr, betas=betas, weight_decay=weight_decay
    )
    sched_g = (
        build_ae_scheduler(opt_g, "cosine", warmup_steps, max_steps, min_lr_ratio=min_lr_ratio)
        if lr_schedule == "cosine"
        else None
    )
    sched_d = (
        build_ae_scheduler(opt_d, "cosine", warmup_steps, max_steps, min_lr_ratio=min_lr_ratio)
        if lr_schedule == "cosine"
        else None
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = CheckpointManager(
        run_dir / "checkpoints",
        keep_last=int(train_cfg.get("keep_last_checkpoints", 3)),
    )

    start_step = 0
    best_val_mel: float | None = None
    loaded_extra: dict[str, Any] = {}
    if resume:
        start_step, best_val_mel = load_ae_checkpoint(
            ckpt_mgr,
            autoencoder=autoencoder,
            discriminator=discriminator,
            opt_g=opt_g,
            opt_d=opt_d,
            sched_g=sched_g,
            sched_d=sched_d,
            map_location=device,
            extra_out=loaded_extra,
        )
        print(f"Resumed from step {start_step} (best_val_mel={best_val_mel})", flush=True)
    elif init_from is not None:
        start_step = init_ae_from_checkpoint(
            init_from,
            autoencoder=autoencoder,
            discriminator=discriminator,
            opt_g=opt_g,
            opt_d=opt_d,
            sched_g=sched_g,
            sched_d=sched_d,
            map_location=device,
            extra_out=loaded_extra,
        )
        print(f"Initialized from {init_from} at step {start_step}", flush=True)

    if lr_schedule != "cosine":
        sched_g = build_ae_scheduler(
            opt_g,
            lr_schedule=lr_schedule,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            decay_steps=decay_steps,
            min_lr_ratio=min_lr_ratio,
            start_step=start_step,
            base_lr=lr,
        )
        sched_d = build_ae_scheduler(
            opt_d,
            lr_schedule=lr_schedule,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            decay_steps=decay_steps,
            min_lr_ratio=min_lr_ratio,
            start_step=start_step,
            base_lr=lr,
        )
    assert sched_g is not None and sched_d is not None

    raw_freeze = train_cfg.get("freeze_encoder", None)
    if raw_freeze is None and init_from is not None:
        freeze_encoder = bool(loaded_extra.get("encoder_frozen", False))
    else:
        freeze_encoder = bool(raw_freeze)

    if freeze_encoder:
        autoencoder.encoder.requires_grad_(False)
        prev_frozen = bool(loaded_extra.get("encoder_frozen", False))
        prev_since = loaded_extra.get("encoder_frozen_since_step")
        if prev_frozen and prev_since is not None:
            encoder_frozen_since_step: int | None = int(prev_since)
        else:
            encoder_frozen_since_step = start_step
    else:
        autoencoder.encoder.requires_grad_(True)
        encoder_frozen_since_step = None

    log_interval = int(train_cfg.get("log_interval", 50))
    val_interval = int(train_cfg.get("val_interval", 1000))
    ckpt_interval = int(train_cfg.get("checkpoint_interval", 2000))

    disc_start_step = int(loss_cfg.get("disc_start_step", 5000))
    raw_disc_segment = loss_cfg.get("disc_segment_samples", None)
    disc_segment_samples = int(raw_disc_segment) if raw_disc_segment is not None else None
    if disc_segment_samples is not None and disc_segment_samples <= 0:
        raise ValueError(f"loss.disc_segment_samples must be positive, got {disc_segment_samples}")
    mel_weight = float(loss_cfg.get("mel_weight", 45.0))
    gan_weight = float(loss_cfg.get("gan_weight", 1.0))
    fm_weight = float(loss_cfg.get("fm_weight", 1.0))
    mrd_weight = float(loss_cfg.get("mrd_weight", 0.1))
    complex_stft_weight = float(loss_cfg.get("complex_stft_weight", mrd_weight))
    kl_weight = float(loss_cfg.get("kl_weight", 1e-3))
    phase_ip_weight = float(loss_cfg.get("phase_ip_weight", 0.0))
    phase_gd_weight = float(loss_cfg.get("phase_gd_weight", 0.0))
    phase_iaf_weight = float(loss_cfg.get("phase_iaf_weight", 0.0))
    phase_start_step = int(loss_cfg.get("phase_start_step", 0))
    has_phase_loss = phase_ip_weight > 0.0 or phase_gd_weight > 0.0 or phase_iaf_weight > 0.0
    grad_clip_gen = float(train_cfg.get("grad_clip_gen", 1000.0))
    grad_clip_disc = float(train_cfg.get("grad_clip_disc", 10.0))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    enc_params = sum(p.numel() for p in autoencoder.encoder.parameters())
    dec_params = sum(p.numel() for p in autoencoder.decoder.parameters())
    mpd_params = sum(p.numel() for p in discriminator.mpd.parameters())
    mrd_params = sum(p.numel() for p in discriminator.mrd.parameters())
    cstft_params = (
        sum(p.numel() for p in discriminator.complex_stft.parameters())
        if discriminator.complex_stft is not None
        else 0
    )
    cstft_str = f", cstft={cstft_params:,}" if discriminator.complex_stft is not None else ""
    print(
        f"Autoencoder ({model_cfg.latent_rate_hz} Hz, frame_size={model_cfg.frame_size}): "
        f"enc={enc_params:,}, dec={dec_params:,}, mpd={mpd_params:,}, "
        f"mrd={mrd_params:,}{cstft_str} | "
        f"dataset={len(train_ds):,}, batch={batch_size}, disc_seg={disc_segment_samples}, "
        f"freeze_enc={freeze_encoder} (since={encoder_frozen_since_step}), "
        f"bf16={use_bf16}, device={device}",
        flush=True,
    )

    step = start_step
    first_metrics: dict[str, float] | None = None
    last_metrics: dict[str, float] = {}
    val_logged_orig = start_step > 0
    total_steps_done = 0
    run_start_time = time.perf_counter()

    with ExperimentLogger(run_dir) as logger:
        if start_step == 0:
            logger.log_config(config)

        data_iter = iter(loader)
        window_start = time.perf_counter()
        window_steps = 0

        while step < max_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            wav = batch["audio"].to(device, non_blocking=True)
            metrics = train_step_autoencoder(
                autoencoder=autoencoder,
                discriminator=discriminator,
                mel_loss_fn=mel_loss_fn,
                opt_g=opt_g,
                opt_d=opt_d,
                wav=wav,
                step=step,
                disc_start_step=disc_start_step,
                disc_segment_samples=disc_segment_samples,
                mel_weight=mel_weight,
                gan_weight=gan_weight,
                fm_weight=fm_weight,
                mrd_weight=mrd_weight,
                complex_stft_weight=complex_stft_weight,
                kl_weight=kl_weight,
                phase_loss_fn=phase_loss_fn,
                phase_ip_weight=phase_ip_weight,
                phase_gd_weight=phase_gd_weight,
                phase_iaf_weight=phase_iaf_weight,
                phase_start_step=phase_start_step,
                grad_clip_gen=grad_clip_gen,
                grad_clip_disc=grad_clip_disc,
                use_bf16=use_bf16,
                freeze_encoder=freeze_encoder,
            )
            sched_g.step()
            sched_d.step()
            step += 1
            window_steps += 1
            total_steps_done += 1

            if first_metrics is None:
                first_metrics = dict(metrics)
            last_metrics = metrics

            if step % log_interval == 0 or step == max_steps or step == start_step + 1:
                elapsed = max(1e-6, time.perf_counter() - window_start)
                steps_per_sec = window_steps / elapsed
                peak_vram_mb = (
                    torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                    if device.type == "cuda"
                    else 0.0
                )
                log_payload = {
                    **metrics,
                    "lr_g": float(opt_g.param_groups[0]["lr"]),
                    "lr_d": float(opt_d.param_groups[0]["lr"]),
                    "steps_per_sec": steps_per_sec,
                    "peak_vram_mb": peak_vram_mb,
                }
                logger.log_scalars(log_payload, step=step, prefix="train")
                phase_str = ""
                if has_phase_loss:
                    ph_w_sum = (
                        phase_ip_weight * metrics["loss_phase_ip"]
                        + phase_gd_weight * metrics["loss_phase_gd"]
                        + phase_iaf_weight * metrics["loss_phase_iaf"]
                    )
                    mel_term = max(1e-8, mel_weight * metrics["loss_mel"])
                    phase_str = (
                        f" ip={metrics['loss_phase_ip']:.3f}"
                        f" gd={metrics['loss_phase_gd']:.3f}"
                        f" iaf={metrics['loss_phase_iaf']:.3f}"
                        f" ph/mel={100.0 * ph_w_sum / mel_term:.1f}%"
                    )
                print(
                    f"[step {step:>6d}/{max_steps}] "
                    f"g={metrics['loss_g_total']:.3f} mel={metrics['loss_mel']:.3f} "
                    f"kl={metrics['loss_kl']:.3f} d={metrics['loss_d_total']:.3f}"
                    f"{phase_str} "
                    f"lr={log_payload['lr_g']:.2e} "
                    f"sps={steps_per_sec:.2f} vram={peak_vram_mb:.0f}MB",
                    flush=True,
                )
                window_start = time.perf_counter()
                window_steps = 0

            if val_interval > 0 and (step % val_interval == 0 or step == max_steps):
                val_metrics = run_validation(
                    autoencoder=autoencoder,
                    mel_loss_fn=mel_loss_fn,
                    val_items=val_items,
                    device=device,
                    logger=logger,
                    step=step,
                    log_originals=not val_logged_orig,
                )
                val_logged_orig = True
                if val_metrics:
                    val_mel = val_metrics["mel_l1"]
                    is_best = best_val_mel is None or val_mel < best_val_mel
                    if is_best:
                        best_val_mel = val_mel
                    print(
                        f"  [val step {step}] mel_l1={val_mel:.4f} kl={val_metrics['kl']:.4f}",
                        flush=True,
                    )
                    if step % ckpt_interval == 0 or step == max_steps or is_best:
                        save_ae_checkpoint(
                            ckpt_mgr,
                            autoencoder,
                            discriminator,
                            opt_g,
                            opt_d,
                            sched_g,
                            sched_d,
                            step=step,
                            best_metric=best_val_mel,
                            is_best=is_best,
                            encoder_frozen=freeze_encoder,
                            encoder_frozen_since_step=encoder_frozen_since_step,
                        )
            elif ckpt_interval > 0 and (step % ckpt_interval == 0 or step == max_steps):
                save_ae_checkpoint(
                    ckpt_mgr,
                    autoencoder,
                    discriminator,
                    opt_g,
                    opt_d,
                    sched_g,
                    sched_d,
                    step=step,
                    best_metric=best_val_mel,
                    is_best=False,
                    encoder_frozen=freeze_encoder,
                    encoder_frozen_since_step=encoder_frozen_since_step,
                )

    total_elapsed = max(1e-6, time.perf_counter() - run_start_time)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "final_step": step,
        "steps_done": total_steps_done,
        "avg_steps_per_sec": total_steps_done / total_elapsed,
        "peak_vram_mb": peak_vram_mb,
        "first_metrics": first_metrics or {},
        "last_metrics": last_metrics,
        "best_val_mel": best_val_mel,
        "latest_checkpoint": str(ckpt_mgr.find_latest() or ""),
    }
