"""Audit speech recordings (manifest or WAV folder) for peak, clip, SNR, silence, endings."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from ktts.data.dataset import load_manifest
from ktts.eval.audit import audit_wav_file, summarize_audit_rows
from ktts.paths import get_data_paths

BASE_METRICS = [
    "peak_dbfs",
    "clip_frac",
    "noise_floor_db",
    "speech_level_db",
    "snr_db",
    "lead_silence_ms",
    "trail_silence_ms",
    "duration_sec",
]

TEACHER_METRICS = [
    "last_char_dur",
    "mean_char_dur",
    "last_char_ratio",
]


def _resolve_audio(raw_path: str, data_root: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return data_root / p if data_root is not None else p


def _load_duration_index(teacher_dir: Path) -> dict[str, Path]:
    """Map utt_id -> duration .npy path from manifests in teacher_dir."""
    index: dict[str, Path] = {}
    for split_name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        mf = teacher_dir / split_name
        if not mf.exists():
            continue
        for rec in load_manifest(mf):
            dur_rel = rec.get("duration_path")
            if dur_rel:
                p = Path(dur_rel)
                index[rec["utt_id"]] = p if p.is_absolute() else teacher_dir / p
    return index


def _audit_one(task: tuple[str, str, str, str | None]) -> dict[str, Any]:
    utt_id, speaker, wav_path_str, dur_path_str = task
    audit = audit_wav_file(Path(wav_path_str))
    row: dict[str, Any] = {
        "utt_id": utt_id,
        "speaker": speaker,
        "peak_dbfs": round(audit.peak_dbfs, 3),
        "clip_frac": round(audit.clip_frac, 6),
        "noise_floor_db": round(audit.noise_floor_db, 3),
        "speech_level_db": round(audit.speech_level_db, 3),
        "snr_db": round(audit.snr_db, 3),
        "lead_silence_ms": round(audit.lead_silence_ms, 2),
        "trail_silence_ms": round(audit.trail_silence_ms, 2),
        "duration_sec": round(audit.duration_sec, 4),
    }
    if dur_path_str is not None:
        dur_path = Path(dur_path_str)
        if dur_path.exists():
            durs = np.load(dur_path).astype(np.float64)
            if durs.size > 0:
                last_d = float(durs[-1])
                mean_d = float(durs.mean())
                row["last_char_dur"] = round(last_d, 3)
                row["mean_char_dur"] = round(mean_d, 3)
                row["last_char_ratio"] = round(last_d / max(mean_d, 1e-6), 4)
            else:
                row["last_char_dur"] = None
                row["mean_char_dur"] = None
                row["last_char_ratio"] = None
        else:
            row["last_char_dur"] = None
            row["mean_char_dur"] = None
            row["last_char_ratio"] = None
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit audio quality and duration endings.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path, help="Input JSONL manifest.")
    src.add_argument("--wav-dir", type=Path, help="Directory of WAV files to audit.")
    parser.add_argument(
        "--teacher-dir",
        type=Path,
        default=None,
        help="Optional extracted teacher data dir (adds last-char duration ratio).",
    )
    parser.add_argument(
        "--worst-fraction",
        type=float,
        default=0.1,
        help="Fraction of lowest-SNR utterances to write to worst_snr.txt.",
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    args = parser.parse_args()

    if not (0.0 <= args.worst_fraction <= 1.0):
        parser.error("--worst-fraction must be between 0 and 1.")

    data_root: Path | None = None
    reports_root: Path | None = None
    try:
        paths = get_data_paths(args.data_dir)
        data_root = paths.root
        reports_root = paths.reports
    except RuntimeError:
        if args.out_dir is None:
            raise

    tasks: list[tuple[str, str, str, str | None]] = []
    use_teacher = args.teacher_dir is not None and args.manifest is not None

    if args.manifest is not None:
        mf_path = args.manifest.expanduser().resolve()
        records = load_manifest(mf_path)
        dur_index: dict[str, Path] = {}
        teacher_dir: Path | None = None
        if use_teacher and args.teacher_dir is not None:
            teacher_dir = args.teacher_dir.expanduser().resolve()
            dur_index = _load_duration_index(teacher_dir)

        for rec in records:
            utt_id = rec["utt_id"]
            speaker = str(rec.get("speaker", "unknown"))
            wav_p = _resolve_audio(rec["audio_path"], data_root)
            dur_p_str: str | None = None
            if use_teacher and teacher_dir is not None:
                dur_p = dur_index.get(utt_id)
                if dur_p is None:
                    cand = teacher_dir / "durations" / speaker / f"{utt_id}.npy"
                    if cand.exists():
                        dur_p = cand
                dur_p_str = str(dur_p) if dur_p is not None else ""
            tasks.append((utt_id, speaker, str(wav_p), dur_p_str))
        default_tag = f"audit_{mf_path.parent.name}_{mf_path.stem}"
    else:
        assert args.wav_dir is not None
        wav_dir = args.wav_dir.expanduser().resolve()
        wav_files = sorted(wav_dir.glob("*.wav"))
        if not wav_files:
            raise ValueError(f"No .wav files found in {wav_dir}")
        spk_label = wav_dir.name
        for wp in wav_files:
            tasks.append((wp.stem, spk_label, str(wp), None))
        default_tag = f"audit_{wav_dir.parent.name}_{wav_dir.name}"

    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else (reports_root / default_tag if reports_root is not None else Path(default_tag))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    if args.workers <= 1 or len(tasks) < 32:
        for t in tqdm(tasks, desc="Auditing"):
            rows.append(_audit_one(t))
    else:
        chunksize = max(1, min(64, len(tasks) // (args.workers * 4)))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in tqdm(
                pool.map(_audit_one, tasks, chunksize=chunksize),
                total=len(tasks),
                desc="Auditing",
            ):
                rows.append(row)

    metric_keys = BASE_METRICS + (TEACHER_METRICS if use_teacher else [])
    fieldnames = ["utt_id", "speaker", *metric_keys]

    csv_path = out_dir / "audit.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_audit_rows(rows, metric_keys)
    summary["source"] = str(
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else args.wav_dir.expanduser().resolve()
    )
    if use_teacher and args.teacher_dir is not None:
        summary["teacher_dir"] = str(args.teacher_dir.expanduser().resolve())

    # Write worst utterances by SNR
    sorted_by_snr = sorted(rows, key=lambda r: float(r["snr_db"]))
    n_worst = int(round(len(sorted_by_snr) * args.worst_fraction))
    if args.worst_fraction > 0 and n_worst == 0 and sorted_by_snr:
        n_worst = 1
    worst_rows = sorted_by_snr[:n_worst]
    worst_path = out_dir / "worst_snr.txt"
    worst_path.write_text(
        "\n".join(r["utt_id"] for r in worst_rows) + ("\n" if worst_rows else ""),
        encoding="utf-8",
    )
    summary["worst_snr_count"] = len(worst_rows)
    summary["worst_snr_cutoff_db"] = (
        round(float(worst_rows[-1]["snr_db"]), 3) if worst_rows else None
    )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved CSV: {csv_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved worst SNR list ({len(worst_rows)} utts): {worst_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
