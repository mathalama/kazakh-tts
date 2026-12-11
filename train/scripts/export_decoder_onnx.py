"""Export autoencoder decoder to ONNX (fp32 + optional dynamic/static INT8) and verify."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

from ktts.data.dataset import load_manifest
from ktts.data.prepare import resample_audio
from ktts.models.autoencoder import AudioDecoder
from ktts.paths import get_data_paths
from ktts.training.train_autoencoder import load_autoencoder_from_checkpoint


class DecoderONNXWrapper(nn.Module):
    """Wraps AudioDecoder to accept (B, T, latent_dim) latents and return (B, samples) audio."""

    def __init__(self, decoder: AudioDecoder) -> None:
        super().__init__()
        self.decoder = decoder

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(latents.transpose(1, 2))


def _resolve_audio(raw_path: str, data_root: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return data_root / p if data_root is not None else p


def _ort_session(onnx_path: Path) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def _verify_against_pytorch(
    wrapper: nn.Module,
    onnx_path: Path,
    latent_dim: int,
    test_lengths: tuple[int, ...] = (25, 73),
) -> dict[str, float]:
    sess = _ort_session(onnx_path)
    max_diff = 0.0
    mean_diffs: list[float] = []
    rng = np.random.default_rng(42)

    with torch.inference_mode():
        for t_len in test_lengths:
            z_np = rng.standard_normal((1, t_len, latent_dim), dtype=np.float32)
            pt_out = wrapper(torch.from_numpy(z_np)).numpy()
            ort_out = sess.run(["audio"], {"latents": z_np})[0]
            if pt_out.shape != ort_out.shape:
                raise RuntimeError(
                    f"Shape mismatch for T={t_len}: PyTorch {pt_out.shape} vs ORT {ort_out.shape}"
                )
            diff = np.abs(pt_out - ort_out)
            max_diff = max(max_diff, float(diff.max()))
            mean_diffs.append(float(diff.mean()))

    return {
        "max_abs_diff": max_diff,
        "mean_abs_diff": float(np.mean(mean_diffs)),
    }


def _collect_calibration_latents(
    model: torch.nn.Module,
    manifest_path: Path,
    data_root: Path,
    num_samples: int,
) -> list[np.ndarray]:
    records = load_manifest(manifest_path)[: max(1, num_samples)]
    if not records:
        raise ValueError(f"No records loaded from {manifest_path}")

    sr = model.cfg.sample_rate
    latents_list: list[np.ndarray] = []
    with torch.inference_mode():
        for rec in records:
            audio_path = _resolve_audio(rec["audio_path"], data_root)
            wav, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if file_sr != sr:
                wav = resample_audio(wav, file_sr, sr)
            wav_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
            mean, _, _ = model.encode_padded(wav_t)  # (1, C, T)
            z_np = np.ascontiguousarray(mean.transpose(1, 2).cpu().numpy(), dtype=np.float32)
            latents_list.append(z_np)
    return latents_list


def _quantize_int8(
    fp32_path: Path,
    calibration_latents: list[np.ndarray],
) -> tuple[Path, Path]:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class _LatentCalibReader(CalibrationDataReader):
        def __init__(self, samples: list[np.ndarray]) -> None:
            self._iter = iter(samples)

        def get_next(self) -> dict[str, np.ndarray] | None:
            item = next(self._iter, None)
            return {"latents": item} if item is not None else None

    dyn_path = fp32_path.with_name(f"{fp32_path.stem}_int8_dynamic.onnx")
    static_path = fp32_path.with_name(f"{fp32_path.stem}_int8_static.onnx")

    with tempfile.TemporaryDirectory() as tmpdir:
        prep_path = Path(tmpdir) / "preprocessed.onnx"
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)

        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(dyn_path),
            weight_type=QuantType.QInt8,
        )

        quantize_static(
            model_input=str(prep_path),
            model_output=str(static_path),
            calibration_data_reader=_LatentCalibReader(calibration_latents),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )

    return dyn_path, static_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export autoencoder decoder to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Autoencoder checkpoint.")
    parser.add_argument("--out", type=Path, required=True, help="Output fp32 ONNX file path.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Also export dynamic and static INT8 quantized models.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Calibration manifest for static INT8 (default: manifests/kazakhtts2/F1/val.jsonl).",
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=50,
        help="Number of calibration utterances for static INT8 (default: 50).",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    args = parser.parse_args()

    import onnx

    ckpt_path = args.checkpoint.expanduser().resolve()
    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model, step = load_autoencoder_from_checkpoint(ckpt_path, device="cpu", istft_impl="matmul")
    wrapper = DecoderONNXWrapper(model.decoder).eval()

    dummy_latents = torch.randn(1, 50, model.cfg.latent_dim, dtype=torch.float32)
    export_kwargs: dict[str, Any] = {
        "input_names": ["latents"],
        "output_names": ["audio"],
        "dynamic_axes": {"latents": {1: "T"}, "audio": {1: "samples"}},
        "opset_version": args.opset,
        "do_constant_folding": True,
    }
    # Use legacy TorchScript ONNX exporter when available so dynamo/onnxscript is not required.
    try:
        torch.onnx.export(wrapper, (dummy_latents,), str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy_latents,), str(out_path), **export_kwargs)

    onnx.checker.check_model(str(out_path))
    fp32_check = _verify_against_pytorch(wrapper, out_path, model.cfg.latent_dim)

    summary: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "step": step,
        "opset": args.opset,
        "fp32_path": str(out_path),
        "fp32_size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
        "fp32_vs_pytorch": fp32_check,
    }

    if args.int8:
        paths = get_data_paths(args.data_dir)
        mf_path = (
            args.manifest.expanduser().resolve()
            if args.manifest is not None
            else paths.kazakhtts2_manifests / "F1" / "val.jsonl"
        )
        calib_latents = _collect_calibration_latents(
            model, mf_path, paths.root, num_samples=args.calib_samples
        )
        dyn_path, static_path = _quantize_int8(out_path, calib_latents)
        dyn_check = _verify_against_pytorch(wrapper, dyn_path, model.cfg.latent_dim)
        static_check = _verify_against_pytorch(wrapper, static_path, model.cfg.latent_dim)
        summary["int8_dynamic_path"] = str(dyn_path)
        summary["int8_dynamic_size_mb"] = round(dyn_path.stat().st_size / (1024.0 * 1024.0), 3)
        summary["int8_dynamic_vs_pytorch"] = dyn_check
        summary["int8_static_path"] = str(static_path)
        summary["int8_static_size_mb"] = round(static_path.stat().st_size / (1024.0 * 1024.0), 3)
        summary["int8_static_vs_pytorch"] = static_check
        summary["calib_samples"] = len(calib_latents)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
