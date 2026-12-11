"""Compute WavLM speaker similarity baselines on original KazakhTTS2 recordings."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ktts.data.dataset import load_manifest
from ktts.eval.audit import WavLMSpeakerEmbedder
from ktts.paths import get_data_paths


def _resolve_audio(raw_path: str, data_root: Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else data_root / p


def _sample_same_speaker_pairs(
    records: list[dict[str, Any]],
    num_pairs: int,
    rng: random.Random,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if len(records) < 2:
        raise ValueError("Need at least 2 recordings for same-speaker pairs.")
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for _ in range(num_pairs):
        a, b = rng.sample(records, 2)
        pairs.append((a, b))
    return pairs


def _sample_cross_speaker_pairs(
    ref_records: list[dict[str, Any]],
    other_records: list[dict[str, Any]],
    num_pairs: int,
    rng: random.Random,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if not ref_records or not other_records:
        raise ValueError("Need non-empty recordings for cross-speaker pairs.")
    return [(rng.choice(ref_records), rng.choice(other_records)) for _ in range(num_pairs)]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="WavLM speaker similarity baseline: F1 vs F1 and F1 vs other speakers."
    )
    parser.add_argument("--ref-speaker", default="F1", help="Reference speaker (default: F1).")
    parser.add_argument("--split", default="val", help="Manifest split (default: val).")
    parser.add_argument("--num-pairs", type=int, default=50, help="Pairs per speaker comparison.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default=None, help="cuda or cpu.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    paths = get_data_paths(args.data_dir)
    mf_root = paths.kazakhtts2_manifests

    speaker_records: dict[str, list[dict[str, Any]]] = {}
    for sub in sorted(mf_root.iterdir()):
        if not sub.is_dir() or sub.name == "all":
            continue
        mf_path = sub / f"{args.split}.jsonl"
        if mf_path.exists():
            recs = load_manifest(mf_path)
            if recs:
                speaker_records[sub.name] = recs

    if args.ref_speaker not in speaker_records:
        raise ValueError(
            f"Reference speaker {args.ref_speaker!r} not found in {mf_root} "
            f"(available: {sorted(speaker_records)})"
        )

    rng = random.Random(args.seed)
    ref_recs = speaker_records[args.ref_speaker]

    pair_groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {
        f"{args.ref_speaker}_vs_{args.ref_speaker}": _sample_same_speaker_pairs(
            ref_recs, args.num_pairs, rng
        )
    }
    for spk in sorted(speaker_records):
        if spk == args.ref_speaker:
            continue
        pair_groups[f"{args.ref_speaker}_vs_{spk}"] = _sample_cross_speaker_pairs(
            ref_recs, speaker_records[spk], args.num_pairs, rng
        )

    embedder = WavLMSpeakerEmbedder(device=args.device)
    emb_cache: dict[Path, torch.Tensor] = {}

    def _get_emb(rec: dict[str, Any]) -> torch.Tensor:
        p = _resolve_audio(rec["audio_path"], paths.root)
        if p not in emb_cache:
            emb_cache[p] = embedder.embed_file(p)
        return emb_cache[p]

    results: dict[str, dict[str, float]] = {}
    for label, pairs in pair_groups.items():
        sims = [float(torch.dot(_get_emb(a), _get_emb(b)).item()) for a, b in pairs]
        arr = np.asarray(sims, dtype=np.float64)
        results[label] = {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
            "num_pairs": len(sims),
        }
        print(
            f"{label:<14s}: mean={results[label]['mean']:.4f} "
            f"(std={results[label]['std']:.4f}, min={results[label]['min']:.4f}, "
            f"max={results[label]['max']:.4f}, n={len(sims)})"
        )

    if args.out is not None:
        out_path = args.out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ref_speaker": args.ref_speaker,
            "split": args.split,
            "num_pairs": args.num_pairs,
            "seed": args.seed,
            "results": results,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
