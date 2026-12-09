"""Compute audio reconstruction metrics on a pair of wav files or two directories."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ktts.eval.audio_metrics import evaluate_directories, evaluate_wav_pair, save_audio_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute audio reconstruction metrics.")
    parser.add_argument("--ref", type=Path, required=True, help="Reference wav file or directory.")
    parser.add_argument("--est", type=Path, required=True, help="Estimated wav file or directory.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    ref = args.ref.expanduser().resolve()
    est = args.est.expanduser().resolve()

    if ref.is_file() and est.is_file():
        metrics = evaluate_wav_pair(ref, est)
        payload = asdict(metrics)
        print(json.dumps(payload, indent=2))
        if args.out is not None:
            save_audio_report(payload, args.out.expanduser().resolve())
        return 0

    if ref.is_dir() and est.is_dir():
        report = evaluate_directories(ref, est)
        print(json.dumps(report["mean"], indent=2))
        if args.out is not None:
            save_audio_report(report, args.out.expanduser().resolve())
            print(f"Saved report: {args.out}")
        return 0

    raise ValueError("--ref and --est must both be files or both be directories")


if __name__ == "__main__":
    raise SystemExit(main())
