"""Analyze autoencoder latent statistics, per-channel KL, dead channels, outliers, smoothness."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from ktts.data.dataset import load_manifest
from ktts.paths import get_data_paths
from ktts.training.train_autoencoder import load_autoencoder_from_checkpoint


def _resolve_audio(raw_path: str, data_root: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return data_root / p if data_root is not None else p


def analyze_latents(
    checkpoint_path: Path,
    manifest_paths: list[Path],
    data_root: Path | None = None,
    num_samples: int = 2000,
    seed: int = 42,
    device: str | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, step = load_autoencoder_from_checkpoint(checkpoint_path, device=dev)
    latent_dim = model.cfg.latent_dim

    rng = random.Random(seed)
    per_manifest = max(1, num_samples // len(manifest_paths))
    selected: list[dict[str, Any]] = []
    manifest_counts: dict[str, int] = {}
    for mf in manifest_paths:
        recs = load_manifest(mf)
        k = min(per_manifest, len(recs))
        chosen = rng.sample(recs, k) if len(recs) > k else list(recs)
        selected.extend(chosen)
        manifest_counts[str(mf)] = len(chosen)

    if not selected:
        raise ValueError("No records found across provided manifests")

    latents_cpu: list[torch.Tensor] = []
    kl_sum = torch.zeros(latent_dim, dtype=torch.float64)
    total_frames = 0

    it = tqdm(selected, desc="Encoding latents") if show_progress else selected
    with torch.inference_mode():
        for rec in it:
            audio_p = _resolve_audio(rec["audio_path"], data_root)
            wav, _ = sf.read(str(audio_p), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(dev)
            mean, logvar, _ = model.encode_padded(wav_t)
            mean_f = mean.squeeze(0).float().cpu()
            logvar_f = logvar.squeeze(0).float().cpu()
            kl = -0.5 * (1.0 + logvar_f - mean_f.pow(2) - torch.exp(logvar_f))
            kl_sum += kl.double().sum(dim=-1)
            total_frames += int(mean_f.shape[-1])
            latents_cpu.append(mean_f)

    all_z = torch.cat(latents_cpu, dim=-1).double()  # (C, total_frames)
    ch_mean = all_z.mean(dim=-1)
    ch_std = all_z.std(dim=-1, unbiased=False).clamp(min=1e-8)

    z_norm = (all_z - ch_mean.unsqueeze(-1)) / ch_std.unsqueeze(-1)
    outlier_frac = float((z_norm.abs() > 4.0).double().mean().item())

    kl_per_ch = kl_sum / max(1, total_frames)
    dead_indices = [i for i, val in enumerate(kl_per_ch.tolist()) if val < 0.01]

    diff_sum = torch.zeros(latent_dim, dtype=torch.float64)
    diff_count = 0
    for z in latents_cpu:
        if z.shape[-1] > 1:
            diff_sum += (z[:, 1:] - z[:, :-1]).abs().double().sum(dim=-1)
            diff_count += int(z.shape[-1] - 1)
    smoothness_per_ch = (diff_sum / max(1, diff_count)) / ch_std

    return {
        "checkpoint": str(checkpoint_path),
        "step": step,
        "latent_rate_hz": model.cfg.latent_rate_hz,
        "latent_dim": latent_dim,
        "num_utterances": len(selected),
        "total_frames": total_frames,
        "manifests": manifest_counts,
        "mean": [round(v, 6) for v in ch_mean.tolist()],
        "std": [round(v, 6) for v in ch_std.tolist()],
        "kl_per_channel": [round(v, 6) for v in kl_per_ch.tolist()],
        "kl_mean": round(float(kl_per_ch.mean().item()), 6),
        "dead_channels_count": len(dead_indices),
        "dead_channel_indices": dead_indices,
        "outlier_fraction_gt4": round(outlier_frac, 6),
        "smoothness_per_channel": [round(v, 6) for v in smoothness_per_ch.tolist()],
        "smoothness_mean": round(float(smoothness_per_ch.mean().item()), 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze autoencoder latent space.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Autoencoder checkpoint.")
    parser.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=None,
        help="JSONL manifests (default: KazakhTTS2 all train + HiFi-TTS all train).",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument("--num-samples", type=int, default=2000, help="Total utterances to encode.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: KTTS_DATA/reports/latent_stats_<run>_step<N>.json).",
    )
    args = parser.parse_args()

    paths = get_data_paths(args.data_dir)
    ckpt_path = args.checkpoint.expanduser().resolve()
    if args.manifests is not None:
        manifest_paths = [p.expanduser().resolve() for p in args.manifests]
    else:
        manifest_paths = [
            paths.kazakhtts2_manifests / "all" / "train.jsonl",
            paths.hifitts_manifests / "all" / "train.jsonl",
        ]

    stats = analyze_latents(
        checkpoint_path=ckpt_path,
        manifest_paths=manifest_paths,
        data_root=paths.root,
        num_samples=args.num_samples,
        seed=args.seed,
        device=args.device,
    )
    out_path = (
        args.out.expanduser().resolve()
        if args.out is not None
        else paths.reports / f"latent_stats_{ckpt_path.parent.parent.name}_step{stats['step']}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Utterances: {stats['num_utterances']} | Frames: {stats['total_frames']} | "
        f"KL mean: {stats['kl_mean']:.4f} | Dead channels (<0.01): "
        f"{stats['dead_channels_count']}/{stats['latent_dim']} | "
        f"|z_norm|>4: {stats['outlier_fraction_gt4'] * 100:.3f}% | "
        f"Smoothness: {stats['smoothness_mean']:.4f}"
    )
    print(f"Saved latent stats: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
