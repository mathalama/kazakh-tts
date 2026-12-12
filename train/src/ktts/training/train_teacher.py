"""Training loop, EMA, checkpointing, and inference helper for the Teacher TTS model."""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from ktts.data.edges import add_left_edge_space, pad_left_edge, trim_edge_audio
from ktts.data.prepare import Alphabet, resample_audio
from ktts.data.teacher_data import (
    BucketBatchSampler,
    TeacherDataset,
    collate_teacher_batch,
    load_exclude_lists,
    text_to_ids,
)
from ktts.models.autoencoder import AudioAutoencoder
from ktts.models.teacher import TeacherConfig, TeacherModel
from ktts.training.checkpoint import CheckpointManager
from ktts.training.logging import ExperimentLogger
from ktts.training.schedule import make_wsd_scheduler
from ktts.training.train_autoencoder import (
    load_autoencoder_from_checkpoint,
    make_warmup_cosine_scheduler,
)


def build_teacher_config(model_cfg: dict[str, Any]) -> TeacherConfig:
    return TeacherConfig(
        vocab_size=int(model_cfg.get("vocab_size", 52)),
        pad_id=int(model_cfg.get("pad_id", 0)),
        latent_dim=int(model_cfg.get("latent_dim", 64)),
        frames_per_latent=int(model_cfg.get("frames_per_latent", 4)),
        text_dim=int(model_cfg.get("text_dim", 512)),
        text_layers=int(model_cfg.get("text_layers", 6)),
        text_heads=int(model_cfg.get("text_heads", 8)),
        text_ffn_mult=int(model_cfg.get("text_ffn_mult", 4)),
        dit_dim=int(model_cfg.get("dit_dim", 512)),
        dit_layers=int(model_cfg.get("dit_layers", 16)),
        dit_heads=int(model_cfg.get("dit_heads", 8)),
        dit_ffn_mult=int(model_cfg.get("dit_ffn_mult", 4)),
        conv_pos_kernel=int(model_cfg.get("conv_pos_kernel", 31)),
        conv_pos_layers=int(model_cfg.get("conv_pos_layers", 2)),
        dur_dim=int(model_cfg.get("dur_dim", 256)),
        dur_layers=int(model_cfg.get("dur_layers", 4)),
        dur_heads=int(model_cfg.get("dur_heads", 4)),
        dur_ffn_mult=int(model_cfg.get("dur_ffn_mult", 4)),
        mask_min_ratio=float(model_cfg.get("mask_min_ratio", 0.7)),
        mask_max_ratio=float(model_cfg.get("mask_max_ratio", 1.0)),
        p_uncond_ctx=float(model_cfg.get("p_uncond_ctx", 0.3)),
        p_uncond_all=float(model_cfg.get("p_uncond_all", 0.2)),
        t_sampling=str(model_cfg.get("t_sampling", "logit_normal")),
        t_mean=float(model_cfg.get("t_mean", 0.0)),
        t_std=float(model_cfg.get("t_std", 1.0)),
        num_speakers=int(model_cfg.get("num_speakers", 0)),
        p_speaker_drop=float(model_cfg.get("p_speaker_drop", 0.2)),
    )


def resolve_speaker_id(speaker_name: str | None, speakers: list[str] | None) -> int | None:
    """Resolve speaker name to 1-based embedding index (None -> unknown/0)."""
    if speaker_name is None:
        return None
    if not speakers:
        raise ValueError(f"Speaker {speaker_name!r} requested, but checkpoint has no speaker list.")
    if speaker_name not in speakers:
        raise ValueError(f"Unknown speaker {speaker_name!r}; available: {speakers}")
    return speakers.index(speaker_name) + 1


def build_teacher_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_schedule: str,
    warmup_steps: int,
    max_steps: int,
    decay_steps: int = 0,
    min_lr_ratio: float = 0.0,
    start_step: int = 0,
    base_lr: float | None = None,
) -> tuple[torch.optim.lr_scheduler.LambdaLR, int | None]:
    """Build cosine or WSD scheduler from current config, positioned at start_step."""
    if base_lr is not None:
        for pg in optimizer.param_groups:
            pg["lr"] = base_lr
            pg["initial_lr"] = base_lr
    elif start_step > 0:
        for pg in optimizer.param_groups:
            pg.setdefault("initial_lr", pg["lr"])

    last_epoch = int(start_step) - 1
    if lr_schedule == "wsd":
        warmup = max(0, int(warmup_steps))
        total = max(1, int(max_steps))
        decay = max(0, int(decay_steps))
        decay_start = max(warmup, total - decay)
        sched = make_wsd_scheduler(
            optimizer,
            warmup_steps=warmup,
            max_steps=total,
            decay_steps=decay,
            min_lr_ratio=min_lr_ratio,
            last_epoch=last_epoch,
        )
        return sched, decay_start
    if lr_schedule == "cosine":
        sched = make_warmup_cosine_scheduler(
            optimizer, warmup_steps=warmup_steps, max_steps=max_steps, min_lr_ratio=min_lr_ratio
        )
        if start_step > 0:
            if base_lr is not None:
                for pg in optimizer.param_groups:
                    pg["lr"] = base_lr
                    pg["initial_lr"] = base_lr
            sched = torch.optim.lr_scheduler.LambdaLR(
                optimizer, sched.lr_lambdas[0], last_epoch=last_epoch
            )
        return sched, None
    raise ValueError(f"Unknown lr_schedule: {lr_schedule!r} (expected 'cosine' or 'wsd')")


def _resolve_path(path_str: str | Path, data_root: Path | None) -> Path:
    p = Path(path_str).expanduser()
    if p.is_absolute():
        return p
    return data_root / p if data_root is not None else p


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ema_decay_for_step(step: int, decay: float) -> float:
    """EMA decay with warmup, so early weights are not dominated by the random init."""
    return min(decay, (1.0 + step) / (10.0 + step))


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters(), strict=True):
        p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers(), strict=True):
        b_ema.copy_(b)


def save_teacher_checkpoint(
    ckpt_mgr: CheckpointManager,
    model: TeacherModel,
    ema_model: TeacherModel,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    best_metric: float | None = None,
    is_best: bool = False,
    latent_stats_path: str | None = None,
    speakers: list[str] | None = None,
    edges: dict[str, Any] | None = None,
    sampler_epoch: int | None = None,
    batch_in_epoch: int | None = None,
) -> Path:
    extra: dict[str, Any] = {
        "model_config": asdict(model.cfg),
        "ema": ema_model.state_dict(),
    }
    if latent_stats_path is not None:
        extra["latent_stats_path"] = latent_stats_path
    if speakers is not None:
        extra["speakers"] = list(speakers)
    if edges is not None:
        extra["edges"] = dict(edges)
    if sampler_epoch is not None:
        extra["sampler_epoch"] = int(sampler_epoch)
    if batch_in_epoch is not None:
        extra["batch_in_epoch"] = int(batch_in_epoch)
    return ckpt_mgr.save(
        model=model,
        step=step,
        optimizer=optimizer,
        scheduler=scheduler,
        best_metric=best_metric,
        is_best=is_best,
        extra=extra,
    )


def load_teacher_checkpoint(
    ckpt_mgr: CheckpointManager,
    model: TeacherModel,
    ema_model: TeacherModel | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    path: Path | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
    return_extra: bool = False,
) -> tuple[int, float | None] | tuple[int, float | None, dict[str, Any]]:
    state = ckpt_mgr.load(
        model=model,
        path=path,
        optimizer=optimizer,
        scheduler=scheduler,
        map_location=map_location,
        restore_rng=restore_rng,
    )
    if state.step > 0 and ema_model is not None and "ema" in state.extra:
        ema_model.load_state_dict(state.extra["ema"])
    if return_extra:
        return state.step, state.best_metric, state.extra
    return state.step, state.best_metric


def load_teacher_from_checkpoint(
    checkpoint_path: Path,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> tuple[TeacherModel, int, dict[str, Any]]:
    """Load TeacherModel (EMA weights by default) for inference."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    extra = payload.get("extra", {})
    if "model_config" not in extra:
        raise ValueError(f"Teacher checkpoint {checkpoint_path} missing extra.model_config")
    cfg = build_teacher_config(extra["model_config"])
    model = TeacherModel(cfg).to(device)
    state_dict = extra["ema"] if (use_ema and "ema" in extra) else payload["model"]
    model.load_state_dict(state_dict)
    model.eval()
    return model, int(payload.get("step", 0)), extra


def train_step_teacher(
    model: TeacherModel,
    ema_model: TeacherModel | None,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, Any],
    step: int,
    *,
    dur_weight: float = 1.0,
    aux_weight: float = 0.1,
    aux_off_step: int = 100000,
    ema_decay: float = 0.9999,
    grad_clip: float = 1.0,
    use_bf16: bool = False,
) -> dict[str, float]:
    """Run one optimization step for the teacher model (DiT + DurationPredictor + Aux)."""
    latents = batch["latents"]
    device_type = latents.device.type
    amp_enabled = bool(use_bf16 and device_type == "cuda")
    use_aux = aux_weight > 0.0 and step < aux_off_step

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
        out = model.compute_loss(
            text_ids=batch["text_ids"],
            text_lens=batch["text_lens"],
            durations=batch["durations"],
            latents=latents,
            latent_lens=batch["latent_lens"],
            speaker_ids=batch.get("speaker_ids"),
            dur_weight=dur_weight,
            aux_weight=aux_weight,
            use_aux=use_aux,
        )
        loss = out["loss_total"]

    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
    optimizer.step()

    if ema_model is not None:
        update_ema(ema_model, model, ema_decay_for_step(step, ema_decay))

    return {
        "loss_total": float(loss.item()),
        "loss_fm": float(out["loss_fm"].item()),
        "loss_dur": float(out["loss_dur"].item()),
        "loss_aux": float(out["loss_aux"].item()),
        "aux_acc": float(out["aux_acc"].item()),
        "grad_norm": grad_norm,
    }


@torch.inference_mode()
def encode_prompt_context(
    prompt_wav_path: Path,
    prompt_text: str,
    alphabet: Alphabet,
    autoencoder: AudioAutoencoder,
    aligner: torch.nn.Module,
    mel_extractor: torch.nn.Module,
    ch_mean: torch.Tensor,
    ch_std: torch.Tensor,
    device: torch.device | str,
    *,
    edges: dict[str, Any] | None = None,
) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    """Encode prompt wav into normalized latents and 100 Hz durations.

    With `edges`, pad/fade only the left side and add a leading space only; the right edge is
    truncated to a multiple of frame_size with no fade-out, no trailing zeros, and no trailing
    space so prompt + target form one continuous utterance.
    """
    dev = torch.device(device)
    wav, sr = sf.read(str(prompt_wav_path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    target_sr = autoencoder.cfg.sample_rate
    if sr != target_sr:
        wav = resample_audio(wav, sr, target_sr)

    frame_size = autoencoder.frame_size  # 960
    if edges:
        wav = pad_left_edge(
            wav,
            sr=target_sr,
            pad_ms=float(edges.get("pad_ms", 100.0)),
            fade_in_ms=float(edges.get("fade_in_ms", 5.0)),
            frame_size=frame_size,
        )
        if len(wav) < frame_size:
            raise ValueError(f"Prompt audio too short ({len(wav)} samples < {frame_size})")
        prompt_ids = text_to_ids(prompt_text, alphabet, edge_spaces=False)
        if edges.get("edge_spaces", False):
            prompt_ids = add_left_edge_space(prompt_ids, alphabet)
    else:
        trunc_len = (len(wav) // frame_size) * frame_size
        if trunc_len < frame_size:
            raise ValueError(f"Prompt audio too short ({len(wav)} samples < {frame_size})")
        wav = wav[:trunc_len]
        prompt_ids = text_to_ids(prompt_text, alphabet, edge_spaces=False)

    wav_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(dev)
    mean, _ = autoencoder.encode(wav_t.unsqueeze(0))
    z_norm = ((mean.float() - ch_mean) / ch_std).squeeze(0).transpose(0, 1)  # (T_p, C)
    mel = mel_extractor(wav_t.unsqueeze(0))
    p_ids_t = torch.tensor(prompt_ids, dtype=torch.long, device=dev)
    p_durs = aligner.durations(p_ids_t, mel.squeeze(0))
    return prompt_ids, p_durs, z_norm


@torch.inference_mode()
def synthesize_from_ids(
    teacher: TeacherModel,
    target_ids: list[int],
    autoencoder: AudioAutoencoder,
    ch_mean: torch.Tensor,
    ch_std: torch.Tensor,
    *,
    prompt_ids: list[int] | None = None,
    prompt_durations: torch.Tensor | None = None,
    prompt_latents: torch.Tensor | None = None,
    speaker_id: int | None = None,
    n_steps: int = 32,
    cfg_scale: float = 2.0,
    sway_coef: float = 0.0,
    noise_temp: float = 1.0,
    cfg_t_min: float = 0.0,
    cfg_t_max: float = 1.0,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    sep_id: int | None = None,
    trim_edge_spaces: bool = False,
    keep_edge_ms: float = 50.0,
) -> tuple[torch.Tensor, float, float]:
    """Synthesize waveform from token IDs with optional prompt context.

    Returns (wav_1d_cpu, latent_sec, decode_sec).
    """
    dev = torch.device(device)
    gen: torch.Generator | None = None
    if seed is not None:
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

    t_lat0 = time.perf_counter()
    if prompt_ids is not None and prompt_durations is not None and prompt_latents is not None:
        # Separate prompt and target with a single space token (no consecutive spaces)
        if sep_id is not None:
            if target_ids and target_ids[0] == sep_id:
                target_ids = target_ids[1:]
            if prompt_ids and prompt_ids[-1] != sep_id:
                target_ids = [sep_id, *target_ids]
        full_ids = prompt_ids + target_ids
        ids_t = torch.tensor(full_ids, dtype=torch.long, device=dev).unsqueeze(0)
        lens_t = torch.tensor([len(full_ids)], dtype=torch.long, device=dev)
        p_len_chars = torch.tensor([len(prompt_ids)], dtype=torch.long, device=dev)
        p_durs_pad = torch.zeros((1, len(full_ids)), dtype=torch.long, device=dev)
        p_durs_pad[0, : len(prompt_ids)] = prompt_durations.to(dev)

        pred_durs = teacher.duration_predictor.predict(
            ids_t, lens_t, prompt_durations=p_durs_pad, prompt_lens=p_len_chars, speaker=speaker_id
        )
        p_lat = prompt_latents.to(dev).unsqueeze(0)  # (1, T_p, C)
        p_lat_len = torch.tensor([prompt_latents.shape[0]], dtype=torch.long, device=dev)
        z_full, _ = teacher.sample(
            ids_t,
            lens_t,
            pred_durs,
            prompt_latents=p_lat,
            prompt_latent_lens=p_lat_len,
            speaker=speaker_id,
            n_steps=n_steps,
            cfg_scale=cfg_scale,
            sway_coef=sway_coef,
            noise_temp=noise_temp,
            cfg_t_min=cfg_t_min,
            cfg_t_max=cfg_t_max,
            generator=gen,
        )
        # Slice only the newly generated target portion
        z_target = z_full[:, prompt_latents.shape[0] :, :]
        lead_frames = int(pred_durs[0, len(prompt_ids)].item())
        trail_frames = int(pred_durs[0, -1].item())
    else:
        ids_t = torch.tensor(target_ids, dtype=torch.long, device=dev).unsqueeze(0)
        lens_t = torch.tensor([len(target_ids)], dtype=torch.long, device=dev)
        pred_durs = teacher.duration_predictor.predict(ids_t, lens_t, speaker=speaker_id)
        z_target, _ = teacher.sample(
            ids_t,
            lens_t,
            pred_durs,
            speaker=speaker_id,
            n_steps=n_steps,
            cfg_scale=cfg_scale,
            sway_coef=sway_coef,
            noise_temp=noise_temp,
            cfg_t_min=cfg_t_min,
            cfg_t_max=cfg_t_max,
            generator=gen,
        )
        lead_frames = int(pred_durs[0, 0].item())
        trail_frames = int(pred_durs[0, -1].item())
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    latent_sec = time.perf_counter() - t_lat0

    t_dec0 = time.perf_counter()
    # Denormalize: (1, T_z, C) -> (1, C, T_z)
    z_denorm = z_target.float().transpose(1, 2) * ch_std.to(dev) + ch_mean.to(dev)
    wav = autoencoder.decode(z_denorm).squeeze(0).float().cpu()
    if trim_edge_spaces and len(target_ids) >= 2:
        hop_length = autoencoder.frame_size // teacher.cfg.frames_per_latent
        wav = trim_edge_audio(
            wav,
            lead_frames=lead_frames,
            trail_frames=trail_frames,
            sr=autoencoder.cfg.sample_rate,
            hop_length=hop_length,
            keep_edge_ms=keep_edge_ms,
        )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    decode_sec = time.perf_counter() - t_dec0
    return wav, latent_sec, decode_sec


def _select_val_synth_samples(
    val_ds: TeacherDataset,
    speaker: str = "F1",
    n_with_prompt: int = 4,
    n_without_prompt: int = 2,
    latent_rate_hz: float = 25.0,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]]]:
    """Pick 1 F1 prompt (3-6 s) and fixed F1 phrases for TensorBoard audio validation."""
    f1_indices = [i for i, r in enumerate(val_ds.records) if r.get("speaker") == speaker]
    if not f1_indices:
        f1_indices = list(range(len(val_ds)))
    if not f1_indices:
        return None, [], []

    min_frames = int(3.0 * latent_rate_hz)
    max_frames = int(6.0 * latent_rate_hz)
    prompt_idx = next(
        (i for i in f1_indices if min_frames <= val_ds.lengths[i] <= max_frames),
        f1_indices[0],
    )
    prompt_item = val_ds[prompt_idx]
    other_indices = [i for i in f1_indices if i != prompt_idx]
    with_prompt = [val_ds[i] for i in other_indices[:n_with_prompt]]
    without_prompt = [
        val_ds[i] for i in other_indices[n_with_prompt : n_with_prompt + n_without_prompt]
    ]
    return prompt_item, with_prompt, without_prompt


@torch.inference_mode()
def run_teacher_validation(
    ema_model: TeacherModel,
    val_loader: DataLoader[dict[str, Any]],
    device: torch.device,
    logger: ExperimentLogger,
    step: int,
    *,
    dur_weight: float = 1.0,
    aux_weight: float = 0.1,
    use_aux: bool = True,
    max_val_batches: int = 32,
    autoencoder: AudioAutoencoder | None = None,
    ch_mean: torch.Tensor | None = None,
    ch_std: torch.Tensor | None = None,
    prompt_item: dict[str, Any] | None = None,
    with_prompt_items: list[dict[str, Any]] | None = None,
    without_prompt_items: list[dict[str, Any]] | None = None,
    sample_steps: int = 32,
    cfg_scale: float = 2.0,
    sep_id: int | None = None,
) -> dict[str, float]:
    """Validate EMA teacher on val_loader and synthesize fixed audio samples."""
    ema_model.eval()
    totals: dict[str, list[float]] = {
        "loss_total": [],
        "loss_fm": [],
        "loss_dur": [],
        "loss_aux": [],
        "aux_acc": [],
    }

    # Fixed masks, t and noise, so val loss is comparable between validations
    fork_devices: list[int] = []
    if device.type == "cuda":
        fork_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(1234)
        for idx, batch in enumerate(val_loader):
            if idx >= max_val_batches:
                break
            out = ema_model.compute_loss(
                text_ids=batch["text_ids"].to(device, non_blocking=True),
                text_lens=batch["text_lens"].to(device, non_blocking=True),
                durations=batch["durations"].to(device, non_blocking=True),
                latents=batch["latents"].to(device, non_blocking=True),
                latent_lens=batch["latent_lens"].to(device, non_blocking=True),
                speaker_ids=batch["speaker_ids"].to(device, non_blocking=True)
                if "speaker_ids" in batch
                else None,
                dur_weight=dur_weight,
                aux_weight=aux_weight,
                use_aux=use_aux,
            )
            for k in totals:
                totals[k].append(float(out[k].item()))

    metrics = {k: float(np.mean(v)) if v else 0.0 for k, v in totals.items()}
    logger.log_scalars(metrics, step=step, prefix="val")

    if autoencoder is not None and ch_mean is not None and ch_std is not None:
        sr = autoencoder.cfg.sample_rate
        if prompt_item is not None and with_prompt_items:
            p_ids = prompt_item["text_ids"].tolist()
            p_durs = prompt_item["durations"]
            p_lats = prompt_item["latents"]
            for i, item in enumerate(with_prompt_items):
                spk_id = item.get("speaker_id") if ema_model.speaker_emb is not None else None
                wav, _, _ = synthesize_from_ids(
                    ema_model,
                    item["text_ids"].tolist(),
                    autoencoder,
                    ch_mean,
                    ch_std,
                    prompt_ids=p_ids,
                    prompt_durations=p_durs,
                    prompt_latents=p_lats,
                    speaker_id=spk_id,
                    n_steps=sample_steps,
                    cfg_scale=cfg_scale,
                    seed=100 + i,
                    device=device,
                    sep_id=sep_id,
                )
                logger.log_audio(f"val_synth/prompted_{item['utt_id']}", wav, sr, step=step)

        if without_prompt_items:
            for i, item in enumerate(without_prompt_items):
                spk_id = item.get("speaker_id") if ema_model.speaker_emb is not None else None
                wav, _, _ = synthesize_from_ids(
                    ema_model,
                    item["text_ids"].tolist(),
                    autoencoder,
                    ch_mean,
                    ch_std,
                    speaker_id=spk_id,
                    n_steps=sample_steps,
                    cfg_scale=cfg_scale,
                    seed=200 + i,
                    device=device,
                )
                logger.log_audio(f"val_synth/unprompted_{item['utt_id']}", wav, sr, step=step)

    logger.flush()
    return metrics


def train_teacher(
    config: dict[str, Any],
    run_dir: Path,
    data_root: Path | None = None,
    resume: bool = False,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Full teacher training entry point."""
    train_cfg = config["training"]
    data_cfg = config["data"]
    loss_cfg = config["loss"]

    _seed_everything(int(train_cfg.get("seed", 42)))

    device = (
        torch.device(device_str)
        if device_str is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_bf16 = bool(
        train_cfg.get("bf16", True) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    )

    teacher_dir = _resolve_path(data_cfg["teacher_dir"], data_root)
    meta_path = teacher_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    alphabet_path = _resolve_path(
        data_cfg.get(
            "alphabet_path", meta.get("alphabet_path", "manifests/kazakhtts2/alphabet.json")
        ),
        data_root,
    )
    alphabet = Alphabet.load(alphabet_path)

    exclude_ids = load_exclude_lists(data_cfg.get("exclude_list"), data_root=data_root)
    edges_meta: dict[str, Any] | None = (
        dict(meta["edges"]) if isinstance(meta.get("edges"), dict) else None
    )

    max_lat_frames = data_cfg.get("max_latent_frames")
    max_lat_int = int(max_lat_frames) if max_lat_frames is not None else None
    train_ds = TeacherDataset(
        manifest_path=teacher_dir / "train.jsonl",
        alphabet=alphabet,
        teacher_dir=teacher_dir,
        max_latent_frames=max_lat_int,
        exclude_ids=exclude_ids,
    )
    speakers = train_ds.speakers
    val_ds = TeacherDataset(
        manifest_path=teacher_dir / "val.jsonl",
        alphabet=alphabet,
        teacher_dir=teacher_dir,
        max_latent_frames=max_lat_int,
        speakers=speakers,
    )

    model_dict = dict(config["model"])
    cfg_vocab_size = model_dict.get("vocab_size")
    if cfg_vocab_size is None:
        model_dict["vocab_size"] = len(alphabet.tokens)
    else:
        cfg_vocab_size = int(cfg_vocab_size)
        if cfg_vocab_size < len(alphabet.tokens):
            raise ValueError(
                f"model.vocab_size ({cfg_vocab_size}) < alphabet size ({len(alphabet.tokens)})"
            )
        model_dict["vocab_size"] = cfg_vocab_size
    model_dict["pad_id"] = alphabet.pad_id
    if "num_speakers" not in model_dict:
        model_dict["num_speakers"] = len(speakers)
    model_cfg = build_teacher_config(model_dict)

    max_frames_per_batch = int(data_cfg.get("max_frames_per_batch", 4000))
    num_workers = int(data_cfg.get("num_workers", 4))
    seed = int(train_cfg.get("seed", 42))
    collate_fn = partial(collate_teacher_batch, pad_id=alphabet.pad_id)

    speaker_weights_cfg = data_cfg.get("speaker_weights") or {}
    sample_weights: list[float] | None = None
    if speaker_weights_cfg:
        sample_weights = [
            float(speaker_weights_cfg.get(str(r.get("speaker", "")), 1.0)) for r in train_ds.records
        ]

    train_sampler = BucketBatchSampler(
        train_ds.lengths,
        max_frames_per_batch=max_frames_per_batch,
        shuffle=True,
        seed=seed,
        weights=sample_weights,
    )
    val_sampler = BucketBatchSampler(
        val_ds.lengths,
        max_frames_per_batch=max_frames_per_batch,
        shuffle=False,
        seed=seed,
    )

    # Count per-speaker samples in a representative epoch (seed + 0) for logging
    epoch_counts_by_speaker: dict[str, int] = {}
    for batch_indices in train_sampler._batches:
        for idx in batch_indices:
            spk = str(train_ds.records[idx].get("speaker", ""))
            epoch_counts_by_speaker[spk] = epoch_counts_by_speaker.get(spk, 0) + 1

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        persistent_workers=(num_workers > 0),
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        num_workers=min(2, num_workers),
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    # Optional autoencoder for validation audio synthesis
    autoencoder: AudioAutoencoder | None = None
    ch_mean: torch.Tensor | None = None
    ch_std: torch.Tensor | None = None
    latent_stats_path_str = data_cfg.get("latent_stats_path") or meta.get("latent_stats_path")
    ae_ckpt_str = data_cfg.get("autoencoder_checkpoint")
    if ae_ckpt_str and latent_stats_path_str:
        ae_path = _resolve_path(ae_ckpt_str, data_root)
        stats_path = _resolve_path(latent_stats_path_str, data_root)
        if ae_path.exists() and stats_path.exists():
            autoencoder, _ = load_autoencoder_from_checkpoint(ae_path, device=device)
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            ch_mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device).view(1, -1, 1)
            ch_std = (
                torch.tensor(stats["std"], dtype=torch.float32, device=device)
                .clamp(min=1e-8)
                .view(1, -1, 1)
            )

    prompt_item, with_prompt_items, without_prompt_items = _select_val_synth_samples(val_ds)

    model = TeacherModel(model_cfg).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.requires_grad_(False)
    ema_model.eval()

    lr = float(train_cfg.get("lr", 1e-4))
    betas = tuple(float(b) for b in train_cfg.get("betas", [0.9, 0.95]))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    warmup_steps = int(train_cfg.get("warmup_steps", 2000))
    max_steps = int(train_cfg.get("max_steps", 300000))
    lr_schedule = str(train_cfg.get("lr_schedule", "cosine"))
    default_decay = int(round(0.1 * max_steps)) if lr_schedule == "wsd" else 0
    decay_steps = int(train_cfg.get("decay_steps", default_decay))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.0))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    ema_decay = float(train_cfg.get("ema_decay", 0.9999))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, weight_decay=weight_decay)

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = CheckpointManager(
        run_dir / "checkpoints",
        keep_last=int(train_cfg.get("keep_last_checkpoints", 3)),
    )

    start_step = 0
    best_val_loss: float | None = None
    resume_extra: dict[str, Any] = {}
    if resume:
        loaded = load_teacher_checkpoint(
            ckpt_mgr,
            model=model,
            ema_model=ema_model,
            optimizer=optimizer,
            scheduler=None,
            map_location=device,
            return_extra=True,
        )
        start_step, best_val_loss, resume_extra = loaded  # type: ignore[misc]
        print(f"Resumed teacher from step {start_step} (best_val={best_val_loss})", flush=True)

    # Always compute LR schedule from current config (allows decay branch on --resume)
    scheduler, decay_start = build_teacher_scheduler(
        optimizer=optimizer,
        lr_schedule=lr_schedule,
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        decay_steps=decay_steps,
        min_lr_ratio=min_lr_ratio,
        start_step=start_step,
        base_lr=lr,
    )

    dur_weight = float(loss_cfg.get("dur_weight", 1.0))
    aux_weight = float(loss_cfg.get("aux_weight", 0.1))
    aux_off_step = int(loss_cfg.get("aux_off_step", 100000))
    log_interval = int(train_cfg.get("log_interval", 50))
    val_interval = int(train_cfg.get("val_interval", 2000))
    ckpt_interval = int(train_cfg.get("checkpoint_interval", 5000))
    val_sample_steps = int(train_cfg.get("val_sample_steps", 32))
    val_cfg_scale = float(train_cfg.get("val_cfg_scale", 2.0))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    text_params = sum(p.numel() for p in model.text_encoder.parameters())
    dur_params = sum(p.numel() for p in model.duration_predictor.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    dit_params = total_params - text_params - dur_params
    print(
        f"Teacher: total={total_params:,} (text={text_params:,}, dit={dit_params:,}, "
        f"dur={dur_params:,}) | vocab={model_cfg.vocab_size}, speakers={speakers} "
        f"(p_drop={model_cfg.p_speaker_drop}) | dataset={len(train_ds):,}, "
        f"max_frames={max_frames_per_batch}, t_sampling={model_cfg.t_sampling}, "
        f"aux_off={aux_off_step}, bf16={use_bf16}, device={device}",
        flush=True,
    )
    print(
        f"Schedule: lr_schedule={lr_schedule}, lr={lr:.2e}, warmup={warmup_steps}, "
        f"max_steps={max_steps}, decay_steps={decay_steps}, decay_start={decay_start}",
        flush=True,
    )
    meta_train_written = meta.get("splits", {}).get("train", {}).get("written")
    print(
        f"Data filter: meta_train={meta_train_written}, excluded={train_ds.excluded_count} "
        f"by_speaker={dict(sorted(train_ds.excluded_by_speaker.items()))}, "
        f"kept_by_speaker={dict(sorted(train_ds.counts_by_speaker.items()))}, "
        f"epoch_by_speaker={dict(sorted(epoch_counts_by_speaker.items()))}",
        flush=True,
    )

    step = start_step
    first_metrics: dict[str, float] | None = None
    last_metrics: dict[str, float] = {}
    total_steps_done = 0
    run_start = time.perf_counter()

    sampler_epoch = int(resume_extra.get("sampler_epoch", 0))
    batch_in_epoch = int(resume_extra.get("batch_in_epoch", 0))

    with ExperimentLogger(run_dir) as logger:
        if start_step == 0:
            logger.log_config(config)

        train_sampler.set_epoch(sampler_epoch)
        if batch_in_epoch >= len(train_sampler):
            sampler_epoch += 1
            batch_in_epoch = 0
        train_sampler.set_epoch(sampler_epoch, skip_batches=batch_in_epoch)
        data_iter = iter(train_loader)
        window_start = time.perf_counter()
        window_steps = 0

        while step < max_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                sampler_epoch += 1
                batch_in_epoch = 0
                train_sampler.set_epoch(sampler_epoch)
                data_iter = iter(train_loader)
                batch = next(data_iter)
            batch_in_epoch += 1

            batch_dev = {
                "text_ids": batch["text_ids"].to(device, non_blocking=True),
                "text_lens": batch["text_lens"].to(device, non_blocking=True),
                "durations": batch["durations"].to(device, non_blocking=True),
                "latents": batch["latents"].to(device, non_blocking=True),
                "latent_lens": batch["latent_lens"].to(device, non_blocking=True),
                "speaker_ids": batch["speaker_ids"].to(device, non_blocking=True),
            }
            metrics = train_step_teacher(
                model=model,
                ema_model=ema_model,
                optimizer=optimizer,
                batch=batch_dev,
                step=step,
                dur_weight=dur_weight,
                aux_weight=aux_weight,
                aux_off_step=aux_off_step,
                ema_decay=ema_decay,
                grad_clip=grad_clip,
                use_bf16=use_bf16,
            )
            scheduler.step()
            step += 1
            window_steps += 1
            total_steps_done += 1

            if first_metrics is None:
                first_metrics = dict(metrics)
            last_metrics = metrics

            if step % log_interval == 0 or step == max_steps or step == start_step + 1:
                elapsed = max(1e-6, time.perf_counter() - window_start)
                sps = window_steps / elapsed
                peak_vram_mb = (
                    torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                    if device.type == "cuda"
                    else 0.0
                )
                lr_now = float(optimizer.param_groups[0]["lr"])
                logger.log_scalars(
                    {**metrics, "lr": lr_now, "steps_per_sec": sps, "peak_vram_mb": peak_vram_mb},
                    step=step,
                    prefix="train",
                )
                print(
                    f"[step {step:>6d}/{max_steps}] "
                    f"tot={metrics['loss_total']:.4f} fm={metrics['loss_fm']:.4f} "
                    f"dur={metrics['loss_dur']:.4f} aux={metrics['loss_aux']:.4f} "
                    f"acc={metrics['aux_acc'] * 100:.1f}% "
                    f"lr={lr_now:.2e} sps={sps:.2f} vram={peak_vram_mb:.0f}MB",
                    flush=True,
                )
                window_start = time.perf_counter()
                window_steps = 0

            if val_interval > 0 and (step % val_interval == 0 or step == max_steps):
                val_metrics = run_teacher_validation(
                    ema_model=ema_model,
                    val_loader=val_loader,
                    device=device,
                    logger=logger,
                    step=step,
                    dur_weight=dur_weight,
                    aux_weight=aux_weight,
                    use_aux=(aux_weight > 0.0 and step < aux_off_step),
                    autoencoder=autoencoder,
                    ch_mean=ch_mean,
                    ch_std=ch_std,
                    prompt_item=prompt_item,
                    with_prompt_items=with_prompt_items,
                    without_prompt_items=without_prompt_items,
                    sample_steps=val_sample_steps,
                    cfg_scale=val_cfg_scale,
                    sep_id=alphabet.char_to_id.get(" "),
                )
                val_loss = val_metrics["loss_total"]
                is_best = best_val_loss is None or val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                print(
                    f"  [val step {step}] tot={val_loss:.4f} fm={val_metrics['loss_fm']:.4f} "
                    f"dur={val_metrics['loss_dur']:.4f} aux={val_metrics['loss_aux']:.4f} "
                    f"acc={val_metrics['aux_acc'] * 100:.1f}%",
                    flush=True,
                )
                if step % ckpt_interval == 0 or step == max_steps or is_best:
                    save_teacher_checkpoint(
                        ckpt_mgr,
                        model,
                        ema_model,
                        optimizer,
                        scheduler,
                        step=step,
                        best_metric=best_val_loss,
                        is_best=is_best,
                        latent_stats_path=str(latent_stats_path_str)
                        if latent_stats_path_str
                        else None,
                        speakers=speakers,
                        edges=edges_meta,
                        sampler_epoch=sampler_epoch,
                        batch_in_epoch=batch_in_epoch,
                    )
            elif ckpt_interval > 0 and (step % ckpt_interval == 0 or step == max_steps):
                save_teacher_checkpoint(
                    ckpt_mgr,
                    model,
                    ema_model,
                    optimizer,
                    scheduler,
                    step=step,
                    best_metric=best_val_loss,
                    is_best=False,
                    latent_stats_path=str(latent_stats_path_str) if latent_stats_path_str else None,
                    speakers=speakers,
                    edges=edges_meta,
                    sampler_epoch=sampler_epoch,
                    batch_in_epoch=batch_in_epoch,
                )

    total_elapsed = max(1e-6, time.perf_counter() - run_start)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "final_step": step,
        "steps_done": total_steps_done,
        "params": {
            "total": total_params,
            "text_encoder": text_params,
            "dit": dit_params,
            "duration_predictor": dur_params,
        },
        "speakers": speakers,
        "vocab_size": model_cfg.vocab_size,
        "lr_schedule": lr_schedule,
        "decay_steps": decay_steps,
        "decay_start": decay_start,
        "excluded_count": train_ds.excluded_count,
        "excluded_by_speaker": dict(sorted(train_ds.excluded_by_speaker.items())),
        "kept_by_speaker": dict(sorted(train_ds.counts_by_speaker.items())),
        "epoch_by_speaker": dict(sorted(epoch_counts_by_speaker.items())),
        "avg_steps_per_sec": total_steps_done / total_elapsed,
        "peak_vram_mb": peak_vram_mb,
        "first_metrics": first_metrics or {},
        "last_metrics": last_metrics,
        "best_val_loss": best_val_loss,
        "latest_checkpoint": str(ckpt_mgr.find_latest() or ""),
    }
