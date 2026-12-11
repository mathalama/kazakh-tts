"""Check autoencoder ISTFT clamp saturation and run magnitude/phase swap listening diagnostics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from ktts.data.dataset import load_manifest
from ktts.data.prepare import resample_audio
from ktts.paths import get_data_paths
from ktts.training.train_autoencoder import load_autoencoder_from_checkpoint

LOG_MAG_CLAMP_THRESHOLD = math.log(100.0)


def _resolve_audio(raw_path: str, data_root: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return data_root / p if data_root is not None else p


def _phase_swap(
    orig: torch.Tensor,
    recon: torch.Tensor,
    *,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (orig_mag + recon_phase, recon_mag + orig_phase) waveforms via STFT/ISTFT."""
    length = orig.shape[-1]
    stft_kwargs = {
        "n_fft": n_fft,
        "hop_length": hop_length,
        "win_length": win_length,
        "window": window,
        "center": True,
        "return_complex": True,
    }
    s_orig = torch.stft(orig, **stft_kwargs)
    s_recon = torch.stft(recon, **stft_kwargs)

    mag_orig = s_orig.abs()
    phase_orig = torch.angle(s_orig)
    mag_recon = s_recon.abs()
    phase_recon = torch.angle(s_recon)

    istft_kwargs = {
        "n_fft": n_fft,
        "hop_length": hop_length,
        "win_length": win_length,
        "window": window,
        "center": True,
        "length": length,
    }
    wav_orig_mag_recon_phase = torch.istft(torch.polar(mag_orig, phase_recon), **istft_kwargs)
    wav_recon_mag_orig_phase = torch.istft(torch.polar(mag_recon, phase_orig), **istft_kwargs)
    return wav_orig_mag_recon_phase, wav_recon_mag_orig_phase


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check autoencoder ISTFT clamp saturation and generate phase-swap audio."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Autoencoder checkpoint.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Evaluation manifest (default: manifests/kazakhtts2/F1/val.jsonl).",
    )
    parser.add_argument("--num-samples", type=int, default=50, help="Utterances for clamp check.")
    parser.add_argument("--num-swap", type=int, default=5, help="Utterances for phase swap.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument("--device", default=None, help="cuda or cpu.")
    args = parser.parse_args()

    paths = get_data_paths(args.data_dir)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    ckpt_path = args.checkpoint.expanduser().resolve()
    model, step = load_autoencoder_from_checkpoint(ckpt_path, device=dev)
    head = model.decoder.head
    sr = model.cfg.sample_rate

    mf_path = (
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else paths.kazakhtts2_manifests / "F1" / "val.jsonl"
    )
    records = load_manifest(mf_path)[: max(0, args.num_samples)]
    if not records:
        raise ValueError(f"No records loaded from {mf_path}")

    run_name = ckpt_path.parent.parent.name
    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else paths.reports / f"check_decoder_{run_name}_step{step}"
    )
    swap_dir = out_dir / "phase_swap"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.num_swap > 0:
        swap_dir.mkdir(parents=True, exist_ok=True)

    captured_log_mag: list[torch.Tensor] = []

    def _capture_out_proj(_mod: torch.nn.Module, _inp: Any, output: torch.Tensor) -> None:
        # output: (B, T+1, n_fft+2) -> transpose to (B, n_fft+2, T+1) and take log_mag half
        log_mag, _ = output.detach().float().transpose(1, 2).chunk(2, dim=1)
        captured_log_mag.append(log_mag.cpu())

    hook_handle = head.out_proj.register_forward_hook(_capture_out_proj)
    window_f32 = head.window.to(dtype=torch.float32, device=dev)

    per_file: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for idx, rec in enumerate(records):
                audio_path = _resolve_audio(rec["audio_path"], paths.root)
                wav, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if file_sr != sr:
                    wav = resample_audio(wav, file_sr, sr)

                peak = float(np.max(np.abs(wav))) if wav.size > 0 else 0.0
                peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))

                captured_log_mag.clear()
                wav_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(dev)
                recon_t, _, _ = model.reconstruct(wav_t, sample=False)
                log_mag = captured_log_mag[-1]  # (1, F, T+1)

                clamped = log_mag > LOG_MAG_CLAMP_THRESHOLD
                bin_frac = float(clamped.float().mean().item())
                frame_frac = float(clamped.any(dim=1).float().mean().item())
                max_log_mag = float(log_mag.max().item())

                per_file.append(
                    {
                        "utt_id": rec["utt_id"],
                        "bin_clamped_frac": round(bin_frac, 6),
                        "frame_clamped_frac": round(frame_frac, 6),
                        "max_log_mag": round(max_log_mag, 4),
                        "peak_dbfs": round(peak_dbfs, 3),
                    }
                )

                if idx < args.num_swap:
                    w_om_rp, w_rm_op = _phase_swap(
                        wav_t.float(),
                        recon_t.float(),
                        n_fft=head.n_fft,
                        hop_length=head.hop_length,
                        win_length=head.win_length,
                        window=window_f32,
                    )
                    utt_dir = swap_dir / f"{idx + 1:02d}_{rec['utt_id']}"
                    utt_dir.mkdir(parents=True, exist_ok=True)
                    sf.write(str(utt_dir / "orig.wav"), np.clip(wav, -1.0, 1.0), sr)
                    sf.write(
                        str(utt_dir / "recon.wav"),
                        np.clip(recon_t.float().cpu().numpy(), -1.0, 1.0),
                        sr,
                    )
                    sf.write(
                        str(utt_dir / "orig_mag_recon_phase.wav"),
                        np.clip(w_om_rp.cpu().numpy(), -1.0, 1.0),
                        sr,
                    )
                    sf.write(
                        str(utt_dir / "recon_mag_orig_phase.wav"),
                        np.clip(w_rm_op.cpu().numpy(), -1.0, 1.0),
                        sr,
                    )
    finally:
        hook_handle.remove()

    bin_fracs = [r["bin_clamped_frac"] for r in per_file]
    frame_fracs = [r["frame_clamped_frac"] for r in per_file]
    max_logs = [r["max_log_mag"] for r in per_file]
    peaks = [r["peak_dbfs"] for r in per_file]

    summary = {
        "checkpoint": str(ckpt_path),
        "step": step,
        "manifest": str(mf_path),
        "num_samples": len(per_file),
        "num_swap": min(args.num_swap, len(per_file)),
        "clamp_threshold_log_mag": round(LOG_MAG_CLAMP_THRESHOLD, 6),
        "mean_bin_clamped_frac": round(float(np.mean(bin_fracs)), 6),
        "max_bin_clamped_frac": round(float(np.max(bin_fracs)), 6),
        "mean_frame_clamped_frac": round(float(np.mean(frame_fracs)), 6),
        "max_frame_clamped_frac": round(float(np.max(frame_fracs)), 6),
        "files_with_any_clamp": sum(1 for v in bin_fracs if v > 0.0),
        "max_log_mag": round(float(np.max(max_logs)), 4),
        "mean_peak_dbfs": round(float(np.mean(peaks)), 3),
    }

    report = {"summary": summary, "per_file": per_file}
    report_path = out_dir / "clamp_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved report: {report_path}")
    if args.num_swap > 0:
        print(f"Saved phase-swap audio: {swap_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
