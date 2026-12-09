"""Analyze raw KazakhTTS2 corpus and save JSON + Markdown reports."""

from __future__ import annotations

import argparse
from pathlib import Path

from ktts.data.analyze import analyze_kazakhtts2, save_report
from ktts.paths import get_data_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze raw KazakhTTS2 dataset.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Explicit raw KazakhTTS2 dir.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Report output directory.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    args = parser.parse_args()

    if args.raw_dir is not None:
        raw_dir = args.raw_dir.expanduser().resolve()
        out_dir = (
            args.out_dir.expanduser().resolve() if args.out_dir else raw_dir.parent / "reports"
        )
    else:
        paths = get_data_paths(args.data_dir)
        raw_dir = paths.kazakhtts2_raw
        out_dir = args.out_dir.expanduser().resolve() if args.out_dir else paths.reports

    report = analyze_kazakhtts2(raw_dir, workers=args.workers)
    json_path, md_path = save_report(report, out_dir=out_dir)
    print(f"Total hours: {report['total_hours']:.2f} h ({report['valid_pairs']} valid pairs)")
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
