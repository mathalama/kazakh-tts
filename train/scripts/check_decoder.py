"""Check autoencoder ISTFT clamp saturation, phase swaps, PESQ, LSC, HF energy, and periodicity."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio
from pesq import PesqError
from pesq import pesq as pesq_score

from ktts.data.dataset import load_manifest
from ktts.data.prepare import resample_audio
from ktts.paths import get_data_paths
from ktts.training.train_autoencoder import load_autoencoder_from_checkpoint

LOG_MAG_CLAMP_THRESHOLD = math.log(100.0)
PESQ_SR = 16000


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


def _compute_pesq_wb(ref: np.ndarray, est: np.ndarray, sr: int) -> float | None:
    n = min(len(ref), len(est))
    if n == 0:
        return None
    ref_16 = resample_audio(ref[:n].astype(np.float32, copy=False), sr, PESQ_SR)
    est_16 = resample_audio(est[:n].astype(np.float32, copy=False), sr, PESQ_SR)
    m = min(len(ref_16), len(est_16))
    try:
        return float(pesq_score(PESQ_SR, ref_16[:m], est_16[:m], "wb"))
    except PesqError:
        return None


def compute_lsc(
    ref: torch.Tensor,
    est: torch.Tensor,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> float:
    """Compute spectral convergence |||S| - |S_hat|||_F / |||S|||_F on STFT 1024/256."""
    n = min(int(ref.shape[-1]), int(est.shape[-1]))
    if n < 2:
        return 0.0
    r = ref[..., :n].float()
    e = est[..., :n].float()
    win = torch.hann_window(n_fft, dtype=torch.float32, device=r.device)
    s_ref = torch.stft(
        r, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=win, return_complex=True
    ).abs()
    s_est = torch.stft(
        e, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=win, return_complex=True
    ).abs()
    denom = float(torch.linalg.norm(s_ref).item())
    if denom <= 1e-12:
        return 0.0
    num = float(torch.linalg.norm(s_ref - s_est).item())
    return num / denom


def compute_band_energy_db(
    wav: torch.Tensor,
    sr: int,
    *,
    f_low: float = 11000.0,
    f_high: float = 12000.0,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> float:
    """Compute energy in [f_low, f_high] Hz in dB relative to full-band recording energy."""
    if wav.shape[-1] < 2:
        return -120.0
    x = wav.float()
    win = torch.hann_window(n_fft, dtype=torch.float32, device=x.device)
    spec = torch.stft(
        x, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=win, return_complex=True
    )
    power = spec.real.square() + spec.imag.square()
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sr)).to(x.device)
    mask = (freqs >= f_low) & (freqs <= f_high)
    band_e = float(power[mask].sum().item())
    total_e = float(power.sum().item())
    if total_e <= 1e-18:
        return -120.0
    return 10.0 * math.log10(max(band_e, 1e-18) / total_e)


def _frame_periodicity(
    wav: torch.Tensor,
    sr: int,
    *,
    frame_time: float = 0.01,
    freq_low: int = 65,
    freq_high: int = 600,
) -> np.ndarray:
    """Estimate per-frame periodicity in [0, 1] using torchaudio detect_pitch_frequency."""
    x = wav.detach().float().cpu()
    if x.ndim > 1:
        x = x.squeeze(0)
    hop = max(1, int(round(sr * frame_time)))
    win_n = max(1, int(round(sr * 0.02)))
    if x.numel() < win_n + hop:
        return np.zeros(0, dtype=np.float32)

    f0 = torchaudio.functional.detect_pitch_frequency(
        x.unsqueeze(0),
        sample_rate=sr,
        frame_time=frame_time,
        freq_low=freq_low,
        freq_high=freq_high,
    ).squeeze(0)
    x_np = x.numpy()
    f0_np = f0.numpy()
    n_frames = len(f0_np)
    periodicity = np.zeros(n_frames, dtype=np.float32)
    n_samples = len(x_np)

    for i in range(n_frames):
        pitch = float(f0_np[i])
        if pitch < freq_low or pitch > freq_high:
            continue
        lag = int(round(sr / pitch))
        start = i * hop
        end = start + win_n
        if lag <= 0 or end + lag > n_samples:
            continue
        a = x_np[start:end]
        b = x_np[start + lag : end + lag]
        norm_a = float(np.sqrt(np.dot(a, a)))
        if norm_a / math.sqrt(win_n) < 1e-3:
            continue
        norm_b = float(np.sqrt(np.dot(b, b)))
        denom = norm_a * norm_b
        if denom <= 1e-12:
            continue
        corr = float(np.dot(a, b) / denom)
        periodicity[i] = max(0.0, min(1.0, corr))
    return periodicity


def compute_periodicity_and_vuv(
    ref: torch.Tensor,
    est: torch.Tensor,
    sr: int,
    *,
    voiced_thresh: float = 0.5,
) -> tuple[float, float]:
    """Compute periodicity RMSE and voiced/unvoiced F1 between reference and estimate."""
    p_ref = _frame_periodicity(ref, sr)
    p_est = _frame_periodicity(est, sr)
    n = min(len(p_ref), len(p_est))
    if n == 0:
        return 0.0, 1.0
    p_ref = p_ref[:n]
    p_est = p_est[:n]
    rmse = float(np.sqrt(np.mean(np.square(p_ref - p_est))))

    v_ref = p_ref >= voiced_thresh
    v_est = p_est >= voiced_thresh
    tp = int(np.sum(v_ref & v_est))
    fp = int(np.sum((~v_ref) & v_est))
    fn = int(np.sum(v_ref & (~v_est)))
    denom = 2 * tp + fp + fn
    vuv_f1 = 1.0 if denom == 0 else float(2 * tp) / float(denom)
    return rmse, vuv_f1


def _format_summary_table(summary: dict[str, Any]) -> str:
    rows = [
        ("checkpoint", Path(summary["checkpoint"]).name),
        ("step", str(summary["step"])),
        ("num_samples / num_swap", f"{summary['num_samples']} / {summary['num_swap']}"),
        (
            "PESQ recon",
            f"{summary['pesq_recon']:.4f}" if summary["pesq_recon"] is not None else "n/a",
        ),
        (
            "PESQ orig_mag + recon_phase",
            f"{summary['pesq_orig_mag_recon_phase']:.4f}"
            if summary["pesq_orig_mag_recon_phase"] is not None
            else "n/a",
        ),
        (
            "PESQ recon_mag + orig_phase",
            f"{summary['pesq_recon_mag_orig_phase']:.4f}"
            if summary["pesq_recon_mag_orig_phase"] is not None
            else "n/a",
        ),
        ("LSC (1024/256)", f"{summary['lsc']:.4f}"),
        ("HF 11-12 kHz orig (dB)", f"{summary['orig_hf_11_12k_db']:.2f}"),
        ("HF 11-12 kHz recon (dB)", f"{summary['recon_hf_11_12k_db']:.2f}"),
        ("HF 11-12 kHz diff (dB)", f"{summary['hf_11_12k_diff_db']:+.2f}"),
        ("Periodicity RMSE", f"{summary['periodicity_rmse']:.4f}"),
        ("V/UV F1", f"{summary['vuv_f1']:.4f}"),
        ("Clamp bin frac", f"{summary['mean_bin_clamped_frac']:.6f}"),
        ("Clamp frame frac", f"{summary['mean_frame_clamped_frac']:.6f}"),
    ]
    w1 = max(len(k) for k, _ in rows)
    w2 = max(len(v) for _, v in rows)
    sep = f"+-{'-' * w1}-+-{'-' * w2}-+"
    lines = [sep, f"| {'Metric'.ljust(w1)} | {'Value'.rjust(w2)} |", sep]
    for k, v in rows:
        lines.append(f"| {k.ljust(w1)} | {v.rjust(w2)} |")
    lines.append(sep)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate decoder quality: clamp, phase swap PESQ, LSC, HF energy, periodicity."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Autoencoder checkpoint.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Evaluation manifest (default: manifests/kazakhtts2/F1/val.jsonl).",
    )
    parser.add_argument("--num-samples", type=int, default=50, help="Utterances to evaluate.")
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
        log_mag, _ = output.detach().float().transpose(1, 2).chunk(2, dim=1)
        captured_log_mag.append(log_mag.cpu())

    hook_handle = head.out_proj.register_forward_hook(_capture_out_proj)
    window_f32 = head.window.to(dtype=torch.float32, device=dev)

    per_file: list[dict[str, Any]] = []
    pesq_recon_vals: list[float] = []
    pesq_om_rp_vals: list[float] = []
    pesq_rm_op_vals: list[float] = []
    lsc_vals: list[float] = []
    orig_hf_vals: list[float] = []
    recon_hf_vals: list[float] = []
    periodicity_rmse_vals: list[float] = []
    vuv_f1_vals: list[float] = []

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
                log_mag = captured_log_mag[-1]

                clamped = log_mag > LOG_MAG_CLAMP_THRESHOLD
                bin_frac = float(clamped.float().mean().item())
                frame_frac = float(clamped.any(dim=1).float().mean().item())
                max_log_mag = float(log_mag.max().item())

                recon_np = np.clip(recon_t.float().cpu().numpy(), -1.0, 1.0)
                p_recon = _compute_pesq_wb(wav, recon_np, sr)
                if p_recon is not None:
                    pesq_recon_vals.append(p_recon)

                lsc = compute_lsc(wav_t.float(), recon_t.float())
                orig_hf = compute_band_energy_db(wav_t.float(), sr)
                recon_hf = compute_band_energy_db(recon_t.float(), sr)
                p_rmse, vuv_f1 = compute_periodicity_and_vuv(wav_t.float(), recon_t.float(), sr)

                lsc_vals.append(lsc)
                orig_hf_vals.append(orig_hf)
                recon_hf_vals.append(recon_hf)
                periodicity_rmse_vals.append(p_rmse)
                vuv_f1_vals.append(vuv_f1)

                row: dict[str, Any] = {
                    "utt_id": rec["utt_id"],
                    "bin_clamped_frac": round(bin_frac, 6),
                    "frame_clamped_frac": round(frame_frac, 6),
                    "max_log_mag": round(max_log_mag, 4),
                    "peak_dbfs": round(peak_dbfs, 3),
                    "pesq_recon": round(p_recon, 4) if p_recon is not None else None,
                    "lsc": round(lsc, 4),
                    "orig_hf_11_12k_db": round(orig_hf, 3),
                    "recon_hf_11_12k_db": round(recon_hf, 3),
                    "periodicity_rmse": round(p_rmse, 4),
                    "vuv_f1": round(vuv_f1, 4),
                }

                if idx < args.num_swap:
                    w_om_rp, w_rm_op = _phase_swap(
                        wav_t.float(),
                        recon_t.float(),
                        n_fft=head.n_fft,
                        hop_length=head.hop_length,
                        win_length=head.win_length,
                        window=window_f32,
                    )
                    om_rp_np = np.clip(w_om_rp.cpu().numpy(), -1.0, 1.0)
                    rm_op_np = np.clip(w_rm_op.cpu().numpy(), -1.0, 1.0)
                    p_om_rp = _compute_pesq_wb(wav, om_rp_np, sr)
                    p_rm_op = _compute_pesq_wb(wav, rm_op_np, sr)
                    if p_om_rp is not None:
                        pesq_om_rp_vals.append(p_om_rp)
                    if p_rm_op is not None:
                        pesq_rm_op_vals.append(p_rm_op)
                    row["pesq_orig_mag_recon_phase"] = (
                        round(p_om_rp, 4) if p_om_rp is not None else None
                    )
                    row["pesq_recon_mag_orig_phase"] = (
                        round(p_rm_op, 4) if p_rm_op is not None else None
                    )

                    utt_dir = swap_dir / f"{idx + 1:02d}_{rec['utt_id']}"
                    utt_dir.mkdir(parents=True, exist_ok=True)
                    sf.write(str(utt_dir / "orig.wav"), np.clip(wav, -1.0, 1.0), sr)
                    sf.write(str(utt_dir / "recon.wav"), recon_np, sr)
                    sf.write(str(utt_dir / "orig_mag_recon_phase.wav"), om_rp_np, sr)
                    sf.write(str(utt_dir / "recon_mag_orig_phase.wav"), rm_op_np, sr)

                per_file.append(row)
    finally:
        hook_handle.remove()

    bin_fracs = [r["bin_clamped_frac"] for r in per_file]
    frame_fracs = [r["frame_clamped_frac"] for r in per_file]
    max_logs = [r["max_log_mag"] for r in per_file]
    peaks = [r["peak_dbfs"] for r in per_file]

    orig_hf_mean = float(np.mean(orig_hf_vals))
    recon_hf_mean = float(np.mean(recon_hf_vals))

    summary = {
        "checkpoint": str(ckpt_path),
        "step": step,
        "manifest": str(mf_path),
        "num_samples": len(per_file),
        "num_swap": min(args.num_swap, len(per_file)),
        "pesq_recon": round(float(np.mean(pesq_recon_vals)), 4) if pesq_recon_vals else None,
        "pesq_orig_mag_recon_phase": (
            round(float(np.mean(pesq_om_rp_vals)), 4) if pesq_om_rp_vals else None
        ),
        "pesq_recon_mag_orig_phase": (
            round(float(np.mean(pesq_rm_op_vals)), 4) if pesq_rm_op_vals else None
        ),
        "lsc": round(float(np.mean(lsc_vals)), 4),
        "orig_hf_11_12k_db": round(orig_hf_mean, 3),
        "recon_hf_11_12k_db": round(recon_hf_mean, 3),
        "hf_11_12k_diff_db": round(recon_hf_mean - orig_hf_mean, 3),
        "periodicity_rmse": round(float(np.mean(periodicity_rmse_vals)), 4),
        "vuv_f1": round(float(np.mean(vuv_f1_vals)), 4),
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

    table_text = _format_summary_table(summary)
    table_path = out_dir / "summary.txt"
    table_path.write_text(table_text + "\n", encoding="utf-8")

    print(table_text)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved report: {report_path}")
    print(f"Saved table:  {table_path}")
    if args.num_swap > 0:
        print(f"Saved phase-swap audio: {swap_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
