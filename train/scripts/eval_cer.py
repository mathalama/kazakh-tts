"""Evaluate CER on a manifest using kazakh-whisper-large-v3-turbo."""

from __future__ import annotations

import argparse
from pathlib import Path

from ktts.eval.cer import DEFAULT_WHISPER_MODEL, evaluate_manifest_cer, save_cer_report
from ktts.paths import get_data_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute CER with Kazakh Whisper.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to JSONL manifest.")
    parser.add_argument(
        "--data-dir", type=Path, default=None, help="Root for relative audio paths."
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="Optional directory with synthesized/reconstructed <utt_id>.wav files.",
    )
    parser.add_argument("--model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    data_root = None
    if args.data_dir is not None:
        data_root = args.data_dir.expanduser().resolve()
    else:
        try:
            data_root = get_data_dir()
        except RuntimeError:
            data_root = None

    report = evaluate_manifest_cer(
        manifest_path=args.manifest.expanduser().resolve(),
        data_root=data_root,
        audio_override_dir=args.audio_dir.expanduser().resolve() if args.audio_dir else None,
        model_id=args.model,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        device=args.device,
    )
    print(f"Samples: {report['num_samples']}, CER: {report['cer'] * 100:.2f}%")
    if args.out is not None:
        save_cer_report(report, args.out.expanduser().resolve())
        print(f"Saved report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
