"""Find truncated utterances in train manifests (letter-ending text and loud ending)."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from tqdm import tqdm

from ktts.data.dataset import load_manifest
from ktts.paths import get_data_paths

NON_LETTER_END = frozenset(".,:;!?-")
SUMMARY_THRESHOLDS = (10.0, 15.0, 20.0)


def classify_text_end(text: str) -> tuple[str, bool]:
    """Return (end_type, is_letter_end) for normalized transcript text."""
    stripped = text.rstrip()
    if not stripped:
        return "empty", False
    last = stripped[-1]
    if last in NON_LETTER_END:
        return last, False
    return "letter", True


def compute_end_rel_db(
    wav: np.ndarray,
    sr: int,
    *,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> float:
    """Return (last_20ms_energy_db - p90_frame_energy_db) in dB."""
    arr = np.asarray(wav, dtype=np.float64)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    n = arr.size
    if n == 0:
        return -120.0

    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))
    sq = np.square(arr)

    if n < frame_len:
        frame_energy = np.array([float(np.mean(sq))], dtype=np.float64)
        end_energy = float(frame_energy[0])
    else:
        csum = np.concatenate(([0.0], np.cumsum(sq)))
        starts = np.arange(0, n - frame_len + 1, hop_len, dtype=np.int64)
        frame_energy = np.maximum((csum[starts + frame_len] - csum[starts]) / frame_len, 0.0)
        end_energy = float(np.mean(sq[-frame_len:]))

    frame_db = 10.0 * np.log10(np.maximum(frame_energy, 1e-12))
    p90_db = float(np.percentile(frame_db, 90))
    end_db = 10.0 * math.log10(max(end_energy, 1e-12))
    return end_db - p90_db


def _resolve_audio(raw_path: str, data_root: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return data_root / p if data_root is not None else p


def _format_threshold(t: float) -> str:
    return str(int(t)) if float(t).is_integer() else f"{t:g}"


def find_truncated_utterances(
    manifest_path: Path,
    out_dir: Path,
    *,
    data_root: Path | None = None,
    loud_end_db: float = 15.0,
    num_workers: int = 8,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Scan train manifest for letter-ending texts and loud endings."""
    records = load_manifest(manifest_path)

    def _process(rec: dict[str, Any]) -> tuple[str, str, str, bool, float]:
        uid = str(rec["utt_id"])
        spk = str(rec.get("speaker", "unknown"))
        end_type, is_letter = classify_text_end(str(rec.get("text", "")))
        audio_p = _resolve_audio(rec["audio_path"], data_root)
        wav, sr = sf.read(str(audio_p), dtype="float32", always_2d=False)
        end_rel_db = compute_end_rel_db(wav, sr)
        return uid, spk, end_type, is_letter, end_rel_db

    rows: list[tuple[str, str, str, bool, float]] = []
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        it = pool.map(_process, records)
        if show_progress:
            it = tqdm(it, total=len(records), desc="Scanning train wavs")
        for row in it:
            rows.append(row)

    thresholds = sorted({*SUMMARY_THRESHOLDS, float(loud_end_db)})
    letter_ids = sorted(uid for uid, _, _, is_letter, _ in rows if is_letter)
    loud_ids_selected = sorted(uid for uid, _, _, _, rel_db in rows if rel_db > -float(loud_end_db))

    counts_by_speaker: dict[str, int] = defaultdict(int)
    letter_by_speaker: dict[str, int] = defaultdict(int)
    counts_by_end_type: dict[str, int] = defaultdict(int)

    for _, spk, end_type, is_letter, _ in rows:
        counts_by_speaker[spk] += 1
        counts_by_end_type[end_type] += 1
        if is_letter:
            letter_by_speaker[spk] += 1

    by_threshold: dict[str, Any] = {}
    for t in thresholds:
        t_key = _format_threshold(t)
        loud_total = 0
        union_total = 0
        only_loud_non_letter = 0
        spk_stats: dict[str, dict[str, int]] = {
            spk: {
                "total": counts_by_speaker[spk],
                "letter_end": letter_by_speaker[spk],
                "loud_end": 0,
                "union": 0,
            }
            for spk in sorted(counts_by_speaker)
        }
        end_type_loud: dict[str, int] = defaultdict(int)

        for _, spk, end_type, is_letter, rel_db in rows:
            is_loud = rel_db > -t
            if is_loud:
                loud_total += 1
                spk_stats[spk]["loud_end"] += 1
                end_type_loud[end_type] += 1
                if not is_letter:
                    only_loud_non_letter += 1
            if is_loud or is_letter:
                union_total += 1
                spk_stats[spk]["union"] += 1

        end_type_stats: dict[str, dict[str, Any]] = {}
        for et in sorted(counts_by_end_type):
            tot_et = counts_by_end_type[et]
            ld_et = end_type_loud[et]
            end_type_stats[et] = {
                "total": tot_et,
                "loud_end": ld_et,
                "loud_frac": round(ld_et / max(1, tot_et), 5),
            }

        by_threshold[t_key] = {
            "threshold_db": t,
            "loud_end_total": loud_total,
            "loud_end_frac": round(loud_total / max(1, len(rows)), 5),
            "only_loud_non_letter": only_loud_non_letter,
            "union_with_letter_end": union_total,
            "union_frac": round(union_total / max(1, len(rows)), 5),
            "by_speaker": spk_stats,
            "by_end_type": end_type_stats,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    t_str = _format_threshold(loud_end_db)
    letter_path = out_dir / "exclude_letter_end.txt"
    loud_path = out_dir / f"exclude_loud_end_{t_str}.txt"
    summary_path = out_dir / "summary.json"

    letter_path.write_text("\n".join(letter_ids) + ("\n" if letter_ids else ""), encoding="utf-8")
    loud_path.write_text(
        "\n".join(loud_ids_selected) + ("\n" if loud_ids_selected else ""), encoding="utf-8"
    )

    summary: dict[str, Any] = {
        "manifest": str(manifest_path),
        "total_utterances": len(rows),
        "loud_end_db": loud_end_db,
        "exclude_letter_end_path": str(letter_path),
        "exclude_loud_end_path": str(loud_path),
        "letter_end_total": len(letter_ids),
        "letter_end_by_speaker": dict(sorted(letter_by_speaker.items())),
        "counts_by_speaker": dict(sorted(counts_by_speaker.items())),
        "counts_by_end_type": dict(sorted(counts_by_end_type.items())),
        "by_threshold_db": by_threshold,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Find truncated utterances in KazakhTTS2 train.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Train manifest (default: manifests/kazakhtts2/all/train.jsonl).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: reports/truncated).",
    )
    parser.add_argument(
        "--loud-end-db",
        type=float,
        default=15.0,
        help="Loud end threshold T in dB below p90 speech frame energy (default: 15).",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    args = parser.parse_args()

    paths = get_data_paths(args.data_dir)
    manifest_path = (
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else paths.kazakhtts2_manifests / "all" / "train.jsonl"
    )
    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else paths.reports / "truncated"
    )

    summary = find_truncated_utterances(
        manifest_path=manifest_path,
        out_dir=out_dir,
        data_root=paths.root,
        loud_end_db=args.loud_end_db,
        num_workers=args.workers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
