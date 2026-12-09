"""Collect reference/reconstructed audio pairs into one folder for listening."""

from __future__ import annotations

import json
import random
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SamplePair:
    utt_id: str
    ref_path: Path
    est_path: Path
    text: str = ""


def collect_samples(
    pairs: Sequence[SamplePair],
    out_dir: Path,
    limit: int = 20,
    shuffle: bool = False,
    seed: int = 42,
) -> Path:
    """Copy reference and reconstructed wavs side-by-side into out_dir with index files."""
    if not pairs:
        raise ValueError("No audio pairs to collect")

    selected = list(pairs)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(selected)
    if limit > 0:
        selected = selected[:limit]

    out_dir.mkdir(parents=True, exist_ok=True)
    index_rows: list[dict[str, Any]] = []
    md_lines = [
        "# Listening Samples",
        "",
        "| # | Utterance | Reference | Reconstructed | Text |",
        "|---:|---|---|---|---|",
    ]

    for idx, pair in enumerate(selected, start=1):
        prefix = f"{idx:03d}_{pair.utt_id}"
        ref_dst = out_dir / f"{prefix}_ref{pair.ref_path.suffix}"
        est_dst = out_dir / f"{prefix}_est{pair.est_path.suffix}"
        shutil.copy2(pair.ref_path, ref_dst)
        shutil.copy2(pair.est_path, est_dst)

        index_rows.append(
            {
                "index": idx,
                "utt_id": pair.utt_id,
                "ref_file": ref_dst.name,
                "est_file": est_dst.name,
                "ref_source": str(pair.ref_path),
                "est_source": str(pair.est_path),
                "text": pair.text,
            }
        )
        safe_text = pair.text.replace("|", "\\|")
        md_lines.append(
            f"| {idx} | `{pair.utt_id}` | `{ref_dst.name}` | `{est_dst.name}` | {safe_text} |"
        )

    (out_dir / "index.json").write_text(
        json.dumps(index_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "index.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out_dir


def pairs_from_directories(ref_dir: Path, est_dir: Path) -> list[SamplePair]:
    """Match .wav files with identical filenames between ref_dir and est_dir."""
    ref_map = {p.stem: p for p in ref_dir.glob("*.wav")}
    est_map = {p.stem: p for p in est_dir.glob("*.wav")}
    common = sorted(set(ref_map) & set(est_map))
    return [
        SamplePair(utt_id=stem, ref_path=ref_map[stem], est_path=est_map[stem])
        for stem in common
    ]
