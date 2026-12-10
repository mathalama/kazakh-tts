"""Training loop for the 100 Hz mel-text neural aligner."""

from __future__ import annotations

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

from ktts.data.dataset import load_manifest
from ktts.data.prepare import Alphabet
from ktts.data.teacher_data import (
    AlignerDataset,
    BucketBatchSampler,
    collate_aligner_batch,
)
from ktts.models.aligner import (
    AlignerConfig,
    AlignerMelExtractor,
    AlignmentModel,
    monotonic_alignment_search,
)
from ktts.training.checkpoint import CheckpointManager
from ktts.training.logging import ExperimentLogger
from ktts.training.train_autoencoder import make_warmup_cosine_scheduler


def build_aligner_config(model_cfg: dict[str, Any]) -> AlignerConfig:
    return AlignerConfig(
        vocab_size=int(model_cfg.get("vocab_size", 52)),
        pad_id=int(model_cfg.get("pad_id", 0)),
        sample_rate=int(model_cfg.get("sample_rate", 24000)),
        n_fft=int(model_cfg.get("n_fft", 960)),
        hop_length=int(model_cfg.get("hop_length", 240)),
        win_length=int(model_cfg.get("win_length", 960)),
        n_mels=int(model_cfg.get("n_mels", 80)),
        f_min=float(model_cfg.get("f_min", 0.0)),
        f_max=float(model_cfg.get("f_max", 12000.0)),
        dim=int(model_cfg.get("dim", 256)),
        temperature=float(model_cfg.get("temperature", 0.0005)),
        beta_binomial_scaling=float(model_cfg.get("beta_binomial_scaling", 1.0)),
    )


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


def prior_weight_for_step(step: int, prior_end_step: int) -> float:
    if prior_end_step <= 0:
        return 0.0
    if step >= prior_end_step:
        return 0.0
    return max(0.0, 1.0 - float(step) / float(prior_end_step))


def train_step_aligner(
    model: AlignmentModel,
    mel_extractor: AlignerMelExtractor,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, Any],
    step: int,
    *,
    prior_end_step: int = 8000,
    bin_start_step: int = 6000,
    bin_weight: float = 1.0,
    grad_clip: float = 1.0,
    use_bf16: bool = False,
) -> dict[str, float]:
    """Run one optimization step for the aligner."""
    wav = batch["wav"]
    text_ids = batch["text_ids"]
    text_lens = batch["text_lens"]
    mel_lens = batch["mel_lens"]
    device_type = wav.device.type
    amp_enabled = bool(use_bf16 and device_type == "cuda")

    p_weight = prior_weight_for_step(step, prior_end_step)
    b_weight = bin_weight if step >= bin_start_step else 0.0

    mel = mel_extractor(wav)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
        out = model.compute_loss(
            text_ids=text_ids,
            mel=mel,
            text_lens=text_lens,
            mel_lens=mel_lens,
            prior_weight=p_weight,
            bin_weight=b_weight,
        )
        loss = out["loss_total"]

    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
    optimizer.step()

    return {
        "loss_total": float(loss.item()),
        "loss_ctc": float(out["loss_ctc"].item()),
        "loss_bin": float(out["loss_bin"].item()),
        "prior_weight": p_weight,
        "bin_weight": b_weight,
        "grad_norm": grad_norm,
    }


def _load_fixed_val_items(
    manifest_path: Path,
    alphabet: Alphabet,
    data_root: Path | None,
    hop_length: int,
    count: int = 4,
) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        return []
    records = load_manifest(manifest_path)
    items: list[dict[str, Any]] = []
    for rec in records:
        text_ids = alphabet.encode(rec["text"])
        if not text_ids:
            continue
        wav_p = _resolve_path(rec["audio_path"], data_root)
        wav, _ = sf.read(str(wav_p), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        n_frames = len(wav) // hop_length
        if n_frames < len(text_ids):
            continue
        wav = wav[: n_frames * hop_length]
        items.append(
            {
                "utt_id": rec["utt_id"],
                "speaker": rec.get("speaker", ""),
                "text": rec["text"],
                "text_ids": torch.tensor(text_ids, dtype=torch.long),
                "wav": torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
                "mel_len": n_frames,
            }
        )
        if len(items) >= count:
            break
    return items


@torch.inference_mode()
def run_aligner_validation(
    model: AlignmentModel,
    mel_extractor: AlignerMelExtractor,
    val_loader: DataLoader[dict[str, Any]],
    fixed_items: list[dict[str, Any]],
    device: torch.device,
    logger: ExperimentLogger,
    step: int,
    max_val_batches: int = 32,
) -> dict[str, float]:
    """Compute validation CTC + binarization loss and log soft/hard attention images."""
    was_training = model.training
    model.eval()

    ctc_vals: list[float] = []
    bin_vals: list[float] = []
    for idx, batch in enumerate(val_loader):
        if idx >= max_val_batches:
            break
        wav = batch["wav"].to(device, non_blocking=True)
        text_ids = batch["text_ids"].to(device, non_blocking=True)
        text_lens = batch["text_lens"].to(device, non_blocking=True)
        mel_lens = batch["mel_lens"].to(device, non_blocking=True)
        mel = mel_extractor(wav)
        out = model.compute_loss(
            text_ids=text_ids,
            mel=mel,
            text_lens=text_lens,
            mel_lens=mel_lens,
            prior_weight=0.0,
            bin_weight=1.0,
        )
        ctc_vals.append(float(out["loss_ctc"].item()))
        bin_vals.append(float(out["loss_bin"].item()))

    for item in fixed_items:
        wav = item["wav"].unsqueeze(0).to(device)
        text_ids = item["text_ids"].unsqueeze(0).to(device)
        text_lens = torch.tensor([len(item["text_ids"])], device=device, dtype=torch.long)
        mel_lens = torch.tensor([item["mel_len"]], device=device, dtype=torch.long)
        mel = mel_extractor(wav)
        out = model.forward(text_ids, mel, text_lens, mel_lens, prior_weight=0.0)
        log_attn = out["log_attn"]  # (1, T, L)
        soft_img = torch.exp(log_attn[0]).transpose(0, 1)  # (L, T)
        hard_img = monotonic_alignment_search(log_attn, text_lens, mel_lens)[0].transpose(0, 1)
        uid = item["utt_id"]
        logger.log_image(f"val_attn/{uid}_soft", soft_img, step=step)
        logger.log_image(f"val_attn/{uid}_hard", hard_img, step=step)

    if was_training:
        model.train()

    metrics = {
        "loss_ctc": float(np.mean(ctc_vals)) if ctc_vals else 0.0,
        "loss_bin": float(np.mean(bin_vals)) if bin_vals else 0.0,
    }
    metrics["loss_total"] = metrics["loss_ctc"] + metrics["loss_bin"]
    logger.log_scalars(metrics, step=step, prefix="val")
    logger.flush()
    return metrics


def load_aligner_from_checkpoint(
    checkpoint_path: Path,
    device: str | torch.device = "cpu",
) -> tuple[AlignmentModel, AlignerMelExtractor, int]:
    """Load an AlignmentModel and its mel extractor for inference."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    extra = payload.get("extra", {})
    if "model_config" not in extra:
        raise ValueError(f"Aligner checkpoint {checkpoint_path} missing extra.model_config")
    cfg = build_aligner_config(extra["model_config"])
    model = AlignmentModel(cfg).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    mel_extractor = AlignerMelExtractor(cfg).to(device)
    mel_extractor.eval()
    return model, mel_extractor, int(payload.get("step", 0))


def train_aligner(
    config: dict[str, Any],
    run_dir: Path,
    data_root: Path | None = None,
    resume: bool = False,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Full aligner training entry point."""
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

    alphabet_path = _resolve_path(data_cfg["alphabet_path"], data_root)
    alphabet = Alphabet.load(alphabet_path)

    model_dict = dict(config["model"])
    model_dict["vocab_size"] = len(alphabet.tokens)
    model_dict["pad_id"] = alphabet.pad_id
    model_cfg = build_aligner_config(model_dict)

    max_frames = data_cfg.get("max_frames")
    max_frames_int = int(max_frames) if max_frames is not None else None
    train_ds = AlignerDataset(
        manifest_path=_resolve_path(data_cfg["train_manifest"], data_root),
        alphabet=alphabet,
        data_root=data_root,
        hop_length=model_cfg.hop_length,
        max_frames=max_frames_int,
    )
    val_ds = AlignerDataset(
        manifest_path=_resolve_path(data_cfg["val_manifest"], data_root),
        alphabet=alphabet,
        data_root=data_root,
        hop_length=model_cfg.hop_length,
        max_frames=max_frames_int,
    )

    max_frames_per_batch = int(data_cfg.get("max_frames_per_batch", 16000))
    num_workers = int(data_cfg.get("num_workers", 4))
    seed = int(train_cfg.get("seed", 42))
    collate_fn = partial(collate_aligner_batch, pad_id=alphabet.pad_id)

    train_sampler = BucketBatchSampler(
        train_ds.lengths,
        max_frames_per_batch=max_frames_per_batch,
        shuffle=True,
        seed=seed,
    )
    val_sampler = BucketBatchSampler(
        val_ds.lengths,
        max_frames_per_batch=max_frames_per_batch,
        shuffle=False,
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        num_workers=min(2, num_workers),
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    fixed_val_items = _load_fixed_val_items(
        manifest_path=_resolve_path(data_cfg["val_manifest"], data_root),
        alphabet=alphabet,
        data_root=data_root,
        hop_length=model_cfg.hop_length,
        count=int(data_cfg.get("val_image_samples", 4)),
    )

    model = AlignmentModel(model_cfg).to(device)
    mel_extractor = AlignerMelExtractor(model_cfg).to(device)

    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    warmup_steps = int(train_cfg.get("warmup_steps", 1000))
    max_steps = int(train_cfg.get("max_steps", 10000))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = make_warmup_cosine_scheduler(optimizer, warmup_steps, max_steps)

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = CheckpointManager(
        run_dir / "checkpoints",
        keep_last=int(train_cfg.get("keep_last_checkpoints", 3)),
    )

    start_step = 0
    best_val_loss: float | None = None
    if resume:
        state = ckpt_mgr.load(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=device,
        )
        start_step = state.step
        best_val_loss = state.best_metric
        print(f"Resumed aligner from step {start_step} (best_val={best_val_loss})", flush=True)

    prior_end_step = int(loss_cfg.get("prior_end_step", 8000))
    bin_start_step = int(loss_cfg.get("bin_start_step", 6000))
    bin_weight = float(loss_cfg.get("bin_weight", 1.0))
    log_interval = int(train_cfg.get("log_interval", 50))
    val_interval = int(train_cfg.get("val_interval", 1000))
    ckpt_interval = int(train_cfg.get("checkpoint_interval", 2000))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"Aligner: params={num_params:,} | dataset={len(train_ds):,}, "
        f"max_frames_per_batch={max_frames_per_batch}, bf16={use_bf16}, device={device}",
        flush=True,
    )

    step = start_step
    first_metrics: dict[str, float] | None = None
    last_metrics: dict[str, float] = {}
    total_steps_done = 0
    run_start = time.perf_counter()

    with ExperimentLogger(run_dir) as logger:
        if start_step == 0:
            logger.log_config(config)

        data_iter = iter(train_loader)
        window_start = time.perf_counter()
        window_steps = 0

        while step < max_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            batch_dev = {
                "wav": batch["wav"].to(device, non_blocking=True),
                "text_ids": batch["text_ids"].to(device, non_blocking=True),
                "text_lens": batch["text_lens"].to(device, non_blocking=True),
                "mel_lens": batch["mel_lens"].to(device, non_blocking=True),
            }
            metrics = train_step_aligner(
                model=model,
                mel_extractor=mel_extractor,
                optimizer=optimizer,
                batch=batch_dev,
                step=step,
                prior_end_step=prior_end_step,
                bin_start_step=bin_start_step,
                bin_weight=bin_weight,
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
                    f"tot={metrics['loss_total']:.4f} ctc={metrics['loss_ctc']:.4f} "
                    f"bin={metrics['loss_bin']:.4f} prior={metrics['prior_weight']:.2f} "
                    f"lr={lr_now:.2e} sps={sps:.2f} vram={peak_vram_mb:.0f}MB",
                    flush=True,
                )
                window_start = time.perf_counter()
                window_steps = 0

            if val_interval > 0 and (step % val_interval == 0 or step == max_steps):
                val_metrics = run_aligner_validation(
                    model=model,
                    mel_extractor=mel_extractor,
                    val_loader=val_loader,
                    fixed_items=fixed_val_items,
                    device=device,
                    logger=logger,
                    step=step,
                )
                val_loss = val_metrics["loss_total"]
                is_best = best_val_loss is None or val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                print(
                    f"  [val step {step}] ctc={val_metrics['loss_ctc']:.4f} "
                    f"bin={val_metrics['loss_bin']:.4f}",
                    flush=True,
                )
                if step % ckpt_interval == 0 or step == max_steps or is_best:
                    ckpt_mgr.save(
                        model=model,
                        step=step,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        best_metric=best_val_loss,
                        is_best=is_best,
                        extra={"model_config": asdict(model_cfg)},
                    )
            elif ckpt_interval > 0 and (step % ckpt_interval == 0 or step == max_steps):
                ckpt_mgr.save(
                    model=model,
                    step=step,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    best_metric=best_val_loss,
                    is_best=False,
                    extra={"model_config": asdict(model_cfg)},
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
        "num_params": num_params,
        "avg_steps_per_sec": total_steps_done / total_elapsed,
        "peak_vram_mb": peak_vram_mb,
        "first_metrics": first_metrics or {},
        "last_metrics": last_metrics,
        "best_val_loss": best_val_loss,
        "latest_checkpoint": str(ckpt_mgr.find_latest() or ""),
    }
