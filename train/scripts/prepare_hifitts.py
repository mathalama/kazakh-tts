"""Prepare HiFi-TTS (clean): 24 kHz wavs, silence trimming, loudness norm, manifests."""

from __future__ import annotations

import argparse
from pathlib import Path

from ktts.data.hifitts import prepare_hifitts
from ktts.data.prepare import PrepareConfig
from ktts.paths import get_data_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare HiFi-TTS clean subset for training.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Explicit raw HiFi-TTS dir.")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Output wav directory.")
    parser.add_argument(
        "--manifests-dir", type=Path, default=None, help="Output manifests directory."
    )
    parser.add_argument("--target-sr", type=int, default=24000)
    parser.add_argument("--top-db", type=float, default=40.0)
    parser.add_argument("--pad-ms", type=float, default=50.0)
    parser.add_argument("--target-dbfs", type=float, default=-20.0)
    parser.add_argument("--min-dur", type=float, default=0.5)
    parser.add_argument("--max-dur", type=float, default=20.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if (
        args.raw_dir is not None
        and args.processed_dir is not None
        and args.manifests_dir is not None
    ):
        raw_dir = args.raw_dir.expanduser().resolve()
        processed_dir = args.processed_dir.expanduser().resolve()
        manifests_dir = args.manifests_dir.expanduser().resolve()
        rel_base = None
    else:
        paths = get_data_paths(args.data_dir)
        raw_dir = args.raw_dir.expanduser().resolve() if args.raw_dir else paths.hifitts_raw
        processed_dir = (
            args.processed_dir.expanduser().resolve()
            if args.processed_dir
            else paths.hifitts_processed
        )
        manifests_dir = (
            args.manifests_dir.expanduser().resolve()
            if args.manifests_dir
            else paths.hifitts_manifests
        )
        rel_base = paths.root

    cfg = PrepareConfig(
        target_sr=args.target_sr,
        top_db=args.top_db,
        pad_ms=args.pad_ms,
        target_dbfs=args.target_dbfs,
        min_duration_sec=args.min_dur,
        max_duration_sec=args.max_dur,
    )
    summary = prepare_hifitts(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        rel_base=rel_base,
        config=cfg,
        workers=args.workers,
    )
    print(
        f"Prepared {summary['kept_entries']}/{summary['raw_entries']} utterances "
        f"({summary['total_hours']:.2f} h), peak_limited={summary['peak_limited_entries']}"
    )
    if summary["dropped_by_reason"]:
        reasons = ", ".join(f"{k}={v}" for k, v in summary["dropped_by_reason"].items())
        print(f"Dropped ({summary['dropped_entries']}): {reasons}")
    print(f"Manifests: {manifests_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
