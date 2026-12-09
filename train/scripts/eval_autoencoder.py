"""Evaluate an audio autoencoder checkpoint on a manifest (audio metrics + CER)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from ktts.data.dataset import load_manifest
from ktts.eval.audio_metrics import compute_audio_metrics
from ktts.eval.cer import DEFAULT_WHISPER_MODEL, KazakhWhisperASR, compute_cer
from ktts.paths import get_data_paths
from ktts.training.train_autoencoder import load_autoencoder_from_checkpoint


def _resolve_audio(raw_path: str, data_root: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return data_root / p if data_root is not None else p


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate audio autoencoder reconstruction.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Autoencoder checkpoint.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="JSONL manifest (default: KTTS_DATA/manifests/kazakhtts2/F1/val.jsonl).",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument(
        "--report-name",
        default=None,
        help="Report base name under KTTS_DATA/reports/ (default: auto from checkpoint).",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Optional sample limit.")
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--whisper-batch-size", type=int, default=8)
    parser.add_argument("--skip-cer", action="store_true", help="Skip Whisper CER evaluation.")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    paths = get_data_paths(args.data_dir)
    ckpt_path = args.checkpoint.expanduser().resolve()
    manifest_path = (
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else paths.kazakhtts2_manifests / "F1" / "val.jsonl"
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model, step = load_autoencoder_from_checkpoint(ckpt_path, device=device)
    records = load_manifest(manifest_path)
    if args.max_samples is not None:
        records = records[: args.max_samples]
    if not records:
        raise ValueError(f"Empty manifest: {manifest_path}")

    report_name = args.report_name or f"ae_eval_{ckpt_path.parent.parent.name}_step{step}"
    report_dir = paths.reports / report_name
    recon_dir = report_dir / "wavs"
    recon_dir.mkdir(parents=True, exist_ok=True)

    orig_paths: list[Path] = []
    recon_paths: list[Path] = []
    references: list[str] = []
    per_file_audio: list[dict[str, Any]] = []

    with torch.inference_mode():
        for rec in tqdm(records, desc="Reconstructing & scoring audio"):
            orig_p = _resolve_audio(rec["audio_path"], paths.root)
            wav, sr = sf.read(str(orig_p), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)

            wav_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(device)
            recon_t, _, _ = model.reconstruct(wav_t, sample=False)
            recon = np.clip(recon_t.cpu().numpy(), -1.0, 1.0)

            out_wav = recon_dir / f"{rec['utt_id']}.wav"
            sf.write(str(out_wav), recon, sr, subtype="PCM_16")

            m = compute_audio_metrics(wav, recon, sample_rate=sr)
            per_file_audio.append({"utt_id": rec["utt_id"], **asdict(m)})
            orig_paths.append(orig_p)
            recon_paths.append(out_wav)
            references.append(rec.get("text", ""))

    # Free autoencoder VRAM before loading Whisper
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def _mean(key: str) -> float | None:
        vals = [r[key] for r in per_file_audio if r[key] is not None]
        return round(float(np.mean(vals)), 6) if vals else None

    audio_summary = {
        "mr_stft": _mean("mr_stft"),
        "mel_l1": _mean("mel_l1"),
        "pesq_wb": _mean("pesq_wb"),
        "stoi": _mean("stoi"),
        "estoi": _mean("estoi"),
        "si_sdr_db": _mean("si_sdr_db"),
    }

    cer_section: dict[str, Any] | None = None
    if not args.skip_cer:
        asr = KazakhWhisperASR(model_id=args.whisper_model, device=device)
        recon_hyps = asr.transcribe_files(recon_paths, batch_size=args.whisper_batch_size)
        orig_hyps = asr.transcribe_files(orig_paths, batch_size=args.whisper_batch_size)
        cer_recon = compute_cer(references, recon_hyps)
        cer_orig = compute_cer(references, orig_hyps)
        cer_section = {
            "model_id": args.whisper_model,
            "cer_reconstructed": round(cer_recon, 6),
            "cer_original": round(cer_orig, 6),
            "cer_delta": round(cer_recon - cer_orig, 6),
        }

    report = {
        "checkpoint": str(ckpt_path),
        "step": step,
        "manifest": str(manifest_path),
        "num_samples": len(records),
        "recon_wav_dir": str(recon_dir),
        "audio_metrics": audio_summary,
        "cer": cer_section,
        "files": per_file_audio,
    }
    report_path = paths.reports / f"{report_name}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Checkpoint: {ckpt_path} (step {step})")
    print(f"Samples: {len(records)} | Reconstructed wavs: {recon_dir}")
    print(f"Audio metrics: {json.dumps(audio_summary)}")
    if cer_section is not None:
        print(
            f"CER original: {cer_section['cer_original'] * 100:.2f}% | "
            f"CER reconstructed: {cer_section['cer_reconstructed'] * 100:.2f}% | "
            f"delta: {cer_section['cer_delta'] * 100:+.2f}%"
        )
    print(f"Saved report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
