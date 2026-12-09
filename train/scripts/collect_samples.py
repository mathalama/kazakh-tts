"""Collect reference and reconstructed wav examples into one folder for listening."""

from __future__ import annotations

import argparse
from pathlib import Path

from ktts.data.dataset import load_manifest
from ktts.eval.samples import SamplePair, collect_samples, pairs_from_directories
from ktts.paths import get_data_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect listening comparison samples.")
    parser.add_argument("--ref-dir", type=Path, default=None, help="Reference wav directory.")
    parser.add_argument("--est-dir", type=Path, required=True, help="Reconstructed wav directory.")
    parser.add_argument(
        "--manifest", type=Path, default=None, help="Optional manifest for text & ref paths."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=None, help="Root for relative manifest paths."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output folder for listening.")
    parser.add_argument("--limit", type=int, default=20, help="Max pairs to copy (0 = all).")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    est_dir = args.est_dir.expanduser().resolve()
    pairs: list[SamplePair] = []

    if args.manifest is not None:
        data_root = None
        if args.data_dir is not None:
            data_root = args.data_dir.expanduser().resolve()
        else:
            try:
                data_root = get_data_dir()
            except RuntimeError:
                data_root = None
        records = load_manifest(args.manifest.expanduser().resolve())
        for rec in records:
            est_p = est_dir / f"{rec['utt_id']}.wav"
            if not est_p.exists():
                continue
            raw_ref = Path(rec["audio_path"])
            if raw_ref.is_absolute():
                ref_p = raw_ref
            else:
                ref_p = data_root / raw_ref if data_root else raw_ref
            if ref_p.exists():
                pairs.append(
                    SamplePair(
                        utt_id=rec["utt_id"],
                        ref_path=ref_p,
                        est_path=est_p,
                        text=rec.get("text", ""),
                    )
                )
    elif args.ref_dir is not None:
        pairs = pairs_from_directories(args.ref_dir.expanduser().resolve(), est_dir)
    else:
        raise ValueError("Provide either --ref-dir or --manifest")

    out_dir = collect_samples(
        pairs=pairs,
        out_dir=args.out_dir.expanduser().resolve(),
        limit=args.limit,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    print(f"Collected samples into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
