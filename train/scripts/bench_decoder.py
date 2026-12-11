"""Benchmark ONNX decoder (speed, INT8 quality, streaming, receptive field) and dummy student."""

from __future__ import annotations

import argparse
import json
import math
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

from ktts.data.dataset import load_manifest
from ktts.data.prepare import resample_audio
from ktts.eval.audio_metrics import compute_audio_metrics, mel_distance
from ktts.models.autoencoder import AutoencoderConfig, ChannelLayerNorm, ConvNeXtBlock
from ktts.paths import get_data_paths
from ktts.training.train_autoencoder import load_autoencoder_from_checkpoint


def _cpu_model_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, _, val = line.partition(":")
                name = val.strip()
                if name:
                    return name
    return platform.processor() or platform.machine()


def _resolve_audio(raw_path: str, data_root: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return data_root / p if data_root is not None else p


def _make_single_core_session(onnx_path: Path) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def compute_decoder_receptive_field(cfg: AutoencoderConfig) -> dict[str, Any]:
    """Compute analytical receptive field of AudioDecoder in 100 Hz and latent frames."""
    # Back-to-front half-receptive field in 100 Hz frames:
    # 1. ISTFT head: replicate pad 1 frame + window length win_length centered at frame.
    #    Samples of frame t depend on frames within ceil((win_length / 2) / hop_length).
    istft_half_100hz = math.ceil((cfg.win_length / 2.0) / cfg.hop_length)
    # 2. decoder_num_layers ConvNeXt blocks with kernel_size=7 at 100 Hz: each adds +/-3 frames.
    blocks_half_100hz = cfg.decoder_num_layers * 3
    total_half_100hz = istft_half_100hz + blocks_half_100hz

    # Map back through num_downsamples ConvTranspose1d(k=4, s=2, p=1) stages to latent rate:
    # Each upsampling stage maps latent index i to [2i - 1, 2i + 2], adding ~1 frame at latent rate.
    half_latent = float(total_half_100hz)
    for _ in range(cfg.num_downsamples):
        half_latent = (half_latent + 1.0) / 2.0

    # 3. in_conv at latent rate: Conv1d(kernel_size=7, padding=3) -> +/-3 latent frames.
    half_latent_total = math.ceil(half_latent) + 3
    total_latent_rf = 2 * half_latent_total + 1

    return {
        "latent_rate_hz": cfg.latent_rate_hz,
        "half_rf_100hz_frames": int(total_half_100hz),
        "half_rf_latent_frames": int(half_latent_total),
        "total_rf_latent_frames": int(total_latent_rf),
        "half_rf_sec": round(half_latent_total / cfg.latent_rate_hz, 4),
        "total_rf_sec": round(total_latent_rf / cfg.latent_rate_hz, 4),
    }


def _benchmark_session(
    sess: Any,
    input_name: str,
    input_tensor: np.ndarray,
    audio_sec: float,
    warmup: int,
    repeats: int,
) -> dict[str, float]:
    for _ in range(warmup):
        sess.run(None, {input_name: input_tensor})

    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sess.run(None, {input_name: input_tensor})
        times.append(time.perf_counter() - t0)

    median_s = float(np.median(times))
    mean_s = float(np.mean(times))
    min_s = float(np.min(times))
    rtf = median_s / audio_sec
    return {
        "audio_sec": audio_sec,
        "median_sec": round(median_s, 5),
        "mean_sec": round(mean_s, 5),
        "min_sec": round(min_s, 5),
        "rtf": round(rtf, 5),
        "realtime_x": round(1.0 / max(rtf, 1e-12), 2),
        "ms_per_audio_sec": round((median_s / audio_sec) * 1000.0, 2),
    }


def _decode_streaming(
    sess: Any,
    latents: np.ndarray,
    frame_size: int,
    chunk_frames: int,
    overlap_frames: int,
) -> tuple[np.ndarray, float]:
    """Decode (1, T, C) latents in chunks with symmetric overlap and stitch."""
    total_frames = latents.shape[1]
    chunks: list[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, total_frames, chunk_frames):
        end = min(total_frames, start + chunk_frames)
        ctx_start = max(0, start - overlap_frames)
        ctx_end = min(total_frames, end + overlap_frames)
        sub_z = np.ascontiguousarray(latents[:, ctx_start:ctx_end, :], dtype=np.float32)
        sub_wav = sess.run(["audio"], {"latents": sub_z})[0][0]
        left_trim = (start - ctx_start) * frame_size
        keep_len = (end - start) * frame_size
        chunks.append(sub_wav[left_trim : left_trim + keep_len])
    elapsed = time.perf_counter() - t0
    return np.concatenate(chunks, axis=0), elapsed


def _eval_quality_against_pytorch(
    sess: Any,
    pt_model: torch.nn.Module,
    records: list[dict[str, Any]],
    data_root: Path,
) -> dict[str, Any]:
    sr = pt_model.cfg.sample_rate
    mel_vs_pt: list[float] = []
    pesq_vs_pt: list[float] = []
    mel_vs_orig: list[float] = []
    pesq_vs_orig: list[float] = []

    with torch.inference_mode():
        for rec in records:
            audio_path = _resolve_audio(rec["audio_path"], data_root)
            wav, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if file_sr != sr:
                wav = resample_audio(wav, file_sr, sr)

            wav_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
            mean, _, orig_len = pt_model.encode_padded(wav_t)
            pt_wav = pt_model.decode(mean)[0, :orig_len].cpu().numpy()

            z_np = np.ascontiguousarray(mean.transpose(1, 2).cpu().numpy(), dtype=np.float32)
            ort_wav = sess.run(["audio"], {"latents": z_np})[0][0, :orig_len]

            m_pt = compute_audio_metrics(pt_wav, ort_wav, sample_rate=sr)
            mel_vs_pt.append(m_pt.mel_l1)
            if m_pt.pesq_wb is not None:
                pesq_vs_pt.append(m_pt.pesq_wb)

            m_orig = compute_audio_metrics(wav[:orig_len], ort_wav, sample_rate=sr)
            mel_vs_orig.append(m_orig.mel_l1)
            if m_orig.pesq_wb is not None:
                pesq_vs_orig.append(m_orig.pesq_wb)

    return {
        "num_samples": len(records),
        "vs_pytorch_fp32": {
            "mel_l1": round(float(np.mean(mel_vs_pt)), 6),
            "pesq_wb": round(float(np.mean(pesq_vs_pt)), 4) if pesq_vs_pt else None,
        },
        "vs_original": {
            "mel_l1": round(float(np.mean(mel_vs_orig)), 6),
            "pesq_wb": round(float(np.mean(pesq_vs_orig)), 4) if pesq_vs_orig else None,
        },
    }


class DummyStudent(nn.Module):
    """Random 1D ConvNeXt student stub at 25 Hz (dim 384, 8 blocks, 64 -> 64)."""

    def __init__(
        self,
        latent_dim: int = 64,
        dim: int = 384,
        intermediate_dim: int = 1152,
        num_layers: int = 8,
    ) -> None:
        super().__init__()
        self.in_conv = nn.Conv1d(latent_dim, dim, kernel_size=7, padding=3)
        self.in_norm = ChannelLayerNorm(dim)
        self.blocks = nn.Sequential(
            *[
                ConvNeXtBlock(dim, intermediate_dim, layer_scale_init=1.0 / num_layers)
                for _ in range(num_layers)
            ]
        )
        self.out_norm = ChannelLayerNorm(dim)
        self.out_conv = nn.Conv1d(dim, latent_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 64) -> (B, T, 64)
        h = self.in_norm(self.in_conv(x.transpose(1, 2)))
        h = self.blocks(h)
        h = self.out_conv(self.out_norm(h))
        return h.transpose(1, 2)


def _benchmark_dummy_student(
    duration_sec: float,
    latent_rate_hz: float,
    warmup: int,
    repeats: int,
    opset: int = 17,
) -> dict[str, Any]:
    torch.manual_seed(0)
    student = DummyStudent().eval()
    n_params = sum(p.numel() for p in student.parameters())
    t_frames = int(round(duration_sec * latent_rate_hz))
    dummy = torch.randn(1, t_frames, 64, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / "dummy_student.onnx"
        export_kwargs: dict[str, Any] = {
            "input_names": ["cond"],
            "output_names": ["latents"],
            "dynamic_axes": {"cond": {1: "T"}, "latents": {1: "T"}},
            "opset_version": opset,
            "do_constant_folding": True,
        }
        try:
            torch.onnx.export(student, (dummy,), str(onnx_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(student, (dummy,), str(onnx_path), **export_kwargs)

        size_mb = round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3)
        sess = _make_single_core_session(onnx_path)
        speed = _benchmark_session(
            sess,
            input_name="cond",
            input_tensor=dummy.numpy(),
            audio_sec=duration_sec,
            warmup=warmup,
            repeats=repeats,
        )

    return {
        "params": n_params,
        "onnx_size_mb": size_mb,
        "speed": speed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark ONNX decoder and dummy student on CPU.")
    parser.add_argument(
        "--onnx",
        type=Path,
        nargs="*",
        default=[],
        help="One or more decoder ONNX files to benchmark.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional PyTorch checkpoint for mel_l1/PESQ quality eval against fp32 PyTorch.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Eval manifest (default: manifests/kazakhtts2/F1/val.jsonl).",
    )
    parser.add_argument("--num-samples", type=int, default=50, help="Utterances for quality eval.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument("--duration-sec", type=float, default=10.0, help="Synthetic latent length.")
    parser.add_argument("--latent-rate", type=float, default=25.0, help="Latent frame rate (Hz).")
    parser.add_argument("--latent-dim", type=int, default=64, help="Latent dimension.")
    parser.add_argument("--sample-rate", type=int, default=24000, help="Audio sample rate.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup runs before timing.")
    parser.add_argument("--repeats", type=int, default=20, help="Timed runs.")
    parser.add_argument(
        "--chunk-sec",
        type=float,
        default=None,
        help="If set, run streaming decode benchmark with this chunk duration in seconds.",
    )
    parser.add_argument(
        "--overlap-frames",
        type=int,
        default=8,
        help="Overlap on each side in latent frames for streaming mode (default: 8).",
    )
    parser.add_argument(
        "--dummy-student",
        action="store_true",
        help="Export and benchmark random 1D ConvNeXt student stub (dim 384, 8 blocks).",
    )
    args = parser.parse_args()

    if not args.onnx and not args.dummy_student:
        parser.error("Provide at least one --onnx path or --dummy-student")

    report: dict[str, Any] = {
        "cpu": _cpu_model_name(),
        "threads": {"intra_op": 1, "inter_op": 1},
    }

    pt_model = None
    eval_records: list[dict[str, Any]] = []
    data_root: Path | None = None
    cfg_for_rf = AutoencoderConfig(sample_rate=args.sample_rate, latent_rate_hz=args.latent_rate)

    if args.checkpoint is not None:
        paths = get_data_paths(args.data_dir)
        data_root = paths.root
        ckpt_path = args.checkpoint.expanduser().resolve()
        pt_model, _ = load_autoencoder_from_checkpoint(ckpt_path, device="cpu")
        cfg_for_rf = pt_model.cfg
        mf_path = (
            args.manifest.expanduser().resolve()
            if args.manifest is not None
            else paths.kazakhtts2_manifests / "F1" / "val.jsonl"
        )
        eval_records = load_manifest(mf_path)[: max(1, args.num_samples)]

    if args.onnx:
        t_frames = int(round(args.duration_sec * args.latent_rate))
        rng = np.random.default_rng(123)
        z_bench = rng.standard_normal((1, t_frames, args.latent_dim), dtype=np.float32)

        if args.chunk_sec is not None:
            report["receptive_field"] = compute_decoder_receptive_field(cfg_for_rf)

        models_report: list[dict[str, Any]] = []
        for onnx_raw in args.onnx:
            onnx_path = onnx_raw.expanduser().resolve()
            sess = _make_single_core_session(onnx_path)
            speed = _benchmark_session(
                sess,
                input_name="latents",
                input_tensor=z_bench,
                audio_sec=args.duration_sec,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            entry: dict[str, Any] = {
                "name": onnx_path.name,
                "path": str(onnx_path),
                "size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
                "speed": speed,
            }

            if pt_model is not None and data_root is not None:
                entry["quality"] = _eval_quality_against_pytorch(
                    sess, pt_model, eval_records, data_root
                )

            if args.chunk_sec is not None:
                chunk_frames = max(1, int(round(args.chunk_sec * args.latent_rate)))
                frame_size = cfg_for_rf.frame_size
                full_wav = sess.run(["audio"], {"latents": z_bench})[0][0]
                stream_wav, stream_sec = _decode_streaming(
                    sess,
                    z_bench,
                    frame_size=frame_size,
                    chunk_frames=chunk_frames,
                    overlap_frames=args.overlap_frames,
                )
                n = min(len(full_wav), len(stream_wav))
                diff = np.abs(full_wav[:n] - stream_wav[:n])
                m_l1 = mel_distance(
                    torch.from_numpy(full_wav[:n]),
                    torch.from_numpy(stream_wav[:n]),
                    sample_rate=cfg_for_rf.sample_rate,
                )
                stream_rtf = stream_sec / args.duration_sec
                entry["streaming"] = {
                    "chunk_sec": args.chunk_sec,
                    "chunk_frames": chunk_frames,
                    "overlap_frames": args.overlap_frames,
                    "max_abs_diff": round(float(diff.max()), 6),
                    "mean_abs_diff": round(float(diff.mean()), 6),
                    "mel_l1": round(m_l1, 6),
                    "stream_rtf": round(stream_rtf, 5),
                    "stream_realtime_x": round(1.0 / max(stream_rtf, 1e-12), 2),
                }

            models_report.append(entry)
        report["models"] = models_report

    if args.dummy_student:
        report["dummy_student"] = _benchmark_dummy_student(
            duration_sec=args.duration_sec,
            latent_rate_hz=args.latent_rate,
            warmup=args.warmup,
            repeats=args.repeats,
        )

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
