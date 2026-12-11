"""Create randomized blind A/B listening trials from two directories of WAV files."""

from __future__ import annotations

import argparse
from pathlib import Path

from ktts.eval.audit import make_blind_ab


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a blind A/B listening test.")
    parser.add_argument("--a-dir", type=Path, required=True, help="Directory of WAVs for system A.")
    parser.add_argument("--b-dir", type=Path, required=True, help="Directory of WAVs for system B.")
    parser.add_argument(
        "--ref-dir", type=Path, default=None, help="Optional directory of reference WAVs."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for trials.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of trials.")
    args = parser.parse_args()

    key = make_blind_ab(
        a_dir=args.a_dir.expanduser().resolve(),
        b_dir=args.b_dir.expanduser().resolve(),
        out_dir=args.out_dir.expanduser().resolve(),
        ref_dir=args.ref_dir.expanduser().resolve() if args.ref_dir is not None else None,
        seed=args.seed,
        limit=args.limit,
    )
    out_dir = args.out_dir.expanduser().resolve()
    print(f"Created {len(key['trials'])} blind A/B trials in {out_dir}")
    print(f"Fill in answers in: {out_dir / 'answers.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
