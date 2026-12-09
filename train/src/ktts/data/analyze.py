"""Analyze raw KazakhTTS2 corpus: speakers, durations, audio format, silence, chars, errors."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from tqdm import tqdm

from ktts.data.text import KAZAKH_LETTERS

# Standard Kazakh Cyrillic alphabet (lowercase) + space + common punctuation
KAZAKH_LOWER = set(KAZAKH_LETTERS)
COMMON_PUNCT = set(" .,!?;:-–—\"'«»()…")

DURATION_BUCKETS: list[tuple[str, float, float]] = [
    ("<1s", 0.0, 1.0),
    ("1-2s", 1.0, 2.0),
    ("2-5s", 2.0, 5.0),
    ("5-10s", 5.0, 10.0),
    ("10-15s", 10.0, 15.0),
    ("15-20s", 15.0, 20.0),
    (">20s", 20.0, float("inf")),
]


@dataclass(frozen=True)
class RawEntry:
    speaker: str
    domain: str
    utt_id: str
    audio_path: Path | None
    text_path: Path | None


def discover_kazakhtts2(root: Path) -> list[RawEntry]:
    """Find (audio, transcript) pairs under KazakhTTS2 directory tree.

    Supports both:
      <root>/<speaker>/<domain>/Audio/*.wav + Transcripts/*.txt
      <root>/<speaker>/Audio/*.wav + Transcripts/*.txt
    and tolerates an extra wrapper directory (e.g. ISSAI_KazakhTTS2/).
    """
    root = root.resolve()
    audio_dirs = sorted(p for p in root.rglob("*") if p.is_dir() and p.name.lower() == "audio")
    if not audio_dirs:
        return []

    entries: list[RawEntry] = []
    for audio_dir in audio_dirs:
        parent = audio_dir.parent
        # Find sibling Transcripts directory (case-insensitive)
        transcript_dir = None
        for sibling in parent.iterdir():
            if sibling.is_dir() and sibling.name.lower() in {"transcripts", "transcript", "texts"}:
                transcript_dir = sibling
                break

        rel_parts = parent.relative_to(root).parts
        # Strip known wrapper directory names
        filtered = [
            p for p in rel_parts if p.lower() not in {"issai_kazakhtts2", "issai_kazakhtts"}
        ]
        if len(filtered) >= 2:
            speaker, domain = filtered[0], "/".join(filtered[1:])
        elif len(filtered) == 1:
            speaker, domain = filtered[0], "default"
        else:
            speaker, domain = "unknown", "default"

        wav_map = {p.stem: p for p in audio_dir.glob("*.wav")}
        txt_map = (
            {p.stem: p for p in transcript_dir.glob("*.txt")} if transcript_dir is not None else {}
        )
        all_stems = sorted(set(wav_map) | set(txt_map))
        for stem in all_stems:
            entries.append(
                RawEntry(
                    speaker=speaker,
                    domain=domain,
                    utt_id=f"{speaker}_{domain.replace('/', '_')}_{stem}",
                    audio_path=wav_map.get(stem),
                    text_path=txt_map.get(stem),
                )
            )
    return entries


def measure_edge_silence_ms(
    audio: np.ndarray,
    sr: int,
    top_db: float = 40.0,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> tuple[float, float]:
    """Return (leading_silence_ms, trailing_silence_ms) based on frame RMS vs peak."""
    if audio.size == 0 or sr <= 0:
        return 0.0, 0.0
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop_len = max(1, int(sr * hop_ms / 1000.0))
    if len(audio) < frame_len:
        return 0.0, 0.0

    # Compute RMS per frame via cumulative sum of squares
    sq = np.square(audio.astype(np.float64, copy=False))
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, len(audio) - frame_len + 1, hop_len)
    rms = np.sqrt(np.maximum((csum[starts + frame_len] - csum[starts]) / frame_len, 0.0))

    max_rms = float(rms.max())
    if max_rms <= 1e-12:
        total_ms = len(audio) * 1000.0 / sr
        return total_ms, total_ms

    thresh = max_rms * (10.0 ** (-top_db / 20.0))
    active = np.flatnonzero(rms >= thresh)
    if active.size == 0:
        total_ms = len(audio) * 1000.0 / sr
        return total_ms, total_ms

    lead_samples = int(starts[active[0]])
    trail_end_sample = int(starts[active[-1]] + frame_len)
    trail_samples = max(0, len(audio) - trail_end_sample)
    return lead_samples * 1000.0 / sr, trail_samples * 1000.0 / sr


def _inspect_entry(entry: RawEntry) -> dict[str, Any]:
    res: dict[str, Any] = {
        "speaker": entry.speaker,
        "domain": entry.domain,
        "utt_id": entry.utt_id,
        "audio_path": str(entry.audio_path) if entry.audio_path else None,
        "text_path": str(entry.text_path) if entry.text_path else None,
        "issues": [],
    }

    if entry.audio_path is None:
        res["issues"].append("missing_audio")
    if entry.text_path is None:
        res["issues"].append("missing_text")

    if entry.text_path is not None:
        try:
            text = entry.text_path.read_text(encoding="utf-8").strip()
            res["text"] = text
            if not text:
                res["issues"].append("empty_text")
        except Exception as exc:
            res["issues"].append(f"text_read_error:{type(exc).__name__}")

    if entry.audio_path is not None:
        try:
            info = sf.info(str(entry.audio_path))
            res["samplerate"] = info.samplerate
            res["channels"] = info.channels
            res["subtype"] = info.subtype
            res["frames"] = info.frames
            duration = info.frames / info.samplerate if info.samplerate > 0 else 0.0
            res["duration"] = duration

            if info.frames == 0:
                res["issues"].append("empty_audio")
            else:
                audio, sr = sf.read(str(entry.audio_path), dtype="float32", always_2d=False)
                if not np.isfinite(audio).all():
                    res["issues"].append("non_finite_audio")
                peak = float(np.max(np.abs(audio)))
                res["peak"] = peak
                if peak <= 1e-6:
                    res["issues"].append("silent_audio")
                else:
                    if peak >= 0.999:
                        res["clipped"] = True
                    lead_ms, trail_ms = measure_edge_silence_ms(audio, sr)
                    res["lead_silence_ms"] = lead_ms
                    res["trail_silence_ms"] = trail_ms
        except Exception as exc:
            res["issues"].append(f"audio_read_error:{type(exc).__name__}")

    return res


def find_license_files(root: Path) -> list[dict[str, str]]:
    """Scan dataset root for license/terms/readme files."""
    found: list[dict[str, str]] = []
    keywords = ("license", "licence", "readme", "terms", "copying")
    for p in sorted(root.rglob("*")):
        if p.is_file() and any(k in p.name.lower() for k in keywords):
            try:
                snippet = p.read_text(encoding="utf-8", errors="replace")[:1000]
            except Exception:
                snippet = "(unreadable)"
            found.append({"path": str(p.relative_to(root)), "preview": snippet})
    return found


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "p50": float(np.percentile(arr, 50)),
        "mean": float(np.mean(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def analyze_kazakhtts2(
    root: Path,
    workers: int = 4,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run full corpus analysis and return a JSON-serializable report dict."""
    entries = discover_kazakhtts2(root)
    if not entries:
        raise FileNotFoundError(f"No KazakhTTS2 Audio/Transcripts pairs found under {root}")

    if workers > 1 and len(entries) > 64:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            it = ex.map(_inspect_entry, entries, chunksize=32)
            if show_progress:
                it = tqdm(it, total=len(entries), desc="Analyzing KazakhTTS2")
            results = list(it)
    else:
        it = (_inspect_entry(e) for e in entries)
        if show_progress:
            it = tqdm(it, total=len(entries), desc="Analyzing KazakhTTS2")
        results = list(it)

    speaker_durs: dict[str, list[float]] = defaultdict(list)
    speaker_domains: dict[str, Counter[str]] = defaultdict(Counter)
    speaker_issues: dict[str, Counter[str]] = defaultdict(Counter)

    all_durations: list[float] = []
    all_text_lens: list[int] = []
    lead_silences: list[float] = []
    trail_silences: list[float] = []
    audio_formats: Counter[str] = Counter()
    char_counts: Counter[str] = Counter()
    issue_counts: Counter[str] = Counter()
    bad_examples: list[dict[str, Any]] = []
    clipped_count = 0

    for r in results:
        spk = r["speaker"]
        dom = r["domain"]
        issues = r["issues"]
        if issues:
            for iss in issues:
                issue_counts[iss] += 1
                speaker_issues[spk][iss] += 1
            if len(bad_examples) < 50:
                bad_examples.append(
                    {
                        "utt_id": r["utt_id"],
                        "issues": issues,
                        "audio_path": r["audio_path"],
                        "text_path": r["text_path"],
                    }
                )

        if "samplerate" in r:
            fmt_key = f"{r['samplerate']}Hz/{r['subtype']}/{r['channels']}ch"
            audio_formats[fmt_key] += 1

        audio_ok = not any(i.startswith("audio_") or i == "empty_audio" for i in issues)
        if "duration" in r and audio_ok:
            dur = float(r["duration"])
            all_durations.append(dur)
            speaker_durs[spk].append(dur)
            speaker_domains[spk][dom] += 1

        if r.get("clipped"):
            clipped_count += 1
        if "lead_silence_ms" in r:
            lead_silences.append(float(r["lead_silence_ms"]))
            trail_silences.append(float(r["trail_silence_ms"]))

        if "text" in r and r["text"]:
            txt = r["text"]
            all_text_lens.append(len(txt))
            char_counts.update(txt)

    # Duration histogram
    dur_hist: dict[str, int] = {name: 0 for name, _, _ in DURATION_BUCKETS}
    for d in all_durations:
        for name, lo, hi in DURATION_BUCKETS:
            if lo <= d < hi:
                dur_hist[name] += 1
                break

    speakers_summary: dict[str, Any] = {}
    for spk in sorted(set(speaker_durs) | set(speaker_issues)):
        durs = speaker_durs.get(spk, [])
        speakers_summary[spk] = {
            "utterances": len(durs),
            "hours": round(sum(durs) / 3600.0, 4),
            "duration_sec": _percentiles(durs),
            "domains": dict(speaker_domains[spk]),
            "issues": dict(speaker_issues[spk]),
        }

    # Character inventory
    chars_table = []
    unexpected_chars = []
    for ch, cnt in char_counts.most_common():
        codepoint = f"U+{ord(ch):04X}"
        name = unicodedata.name(ch, "UNKNOWN")
        row = {"char": ch, "codepoint": codepoint, "name": name, "count": cnt}
        chars_table.append(row)
        if ch.lower() not in KAZAKH_LOWER and ch not in COMMON_PUNCT:
            unexpected_chars.append(row)

    total_hours = sum(all_durations) / 3600.0
    valid_pairs = sum(1 for r in results if not r["issues"])

    return {
        "root": str(root),
        "total_entries": len(results),
        "valid_pairs": valid_pairs,
        "total_hours": round(total_hours, 4),
        "clipped_files": clipped_count,
        "speakers": speakers_summary,
        "duration_sec": _percentiles(all_durations),
        "duration_histogram": dur_hist,
        "text_length_chars": _percentiles([float(x) for x in all_text_lens]),
        "audio_formats": dict(audio_formats),
        "edge_silence_ms": {
            "leading": _percentiles(lead_silences),
            "trailing": _percentiles(trail_silences),
        },
        "characters": {
            "unique_count": len(chars_table),
            "total_chars": sum(char_counts.values()),
            "frequencies": chars_table,
            "unexpected": unexpected_chars,
        },
        "issues": {
            "counts": dict(issue_counts),
            "examples": bad_examples,
        },
        "license_files": find_license_files(root),
    }


def format_report_markdown(report: dict[str, Any]) -> str:
    """Render analysis report dict as readable Markdown."""
    lines: list[str] = [
        "# KazakhTTS2 Analysis Report",
        "",
        f"- Root: `{report['root']}`",
        f"- Total entries: {report['total_entries']}",
        f"- Valid pairs: {report['valid_pairs']}",
        f"- Total hours: {report['total_hours']:.2f} h",
        f"- Clipped files (peak >= 0.999): {report['clipped_files']}",
        "",
        "## Speakers",
        "",
        "| Speaker | Utterances | Hours | Median (s) | P95 (s) | Max (s) | Issues |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for spk, info in report["speakers"].items():
        d = info["duration_sec"]
        n_iss = sum(info["issues"].values())
        lines.append(
            f"| {spk} | {info['utterances']} | {info['hours']:.2f} | "
            f"{d.get('p50', 0):.2f} | {d.get('p95', 0):.2f} | {d.get('max', 0):.2f} | {n_iss} |"
        )

    lines += ["", "## Duration Distribution", "", "| Bucket | Count |", "|---|---:|"]
    for bucket, cnt in report["duration_histogram"].items():
        lines.append(f"| {bucket} | {cnt} |")

    lines += ["", "## Audio Formats", "", "| Format | Count |", "|---|---:|"]
    for fmt, cnt in report["audio_formats"].items():
        lines.append(f"| `{fmt}` | {cnt} |")

    sil = report["edge_silence_ms"]
    lead = sil["leading"]
    trail = sil["trailing"]
    lines += [
        "",
        "## Edge Silence (ms)",
        "",
        f"- Leading: p50={lead.get('p50', 0):.1f}, "
        f"p90={lead.get('p90', 0):.1f}, max={lead.get('max', 0):.1f}",
        f"- Trailing: p50={trail.get('p50', 0):.1f}, "
        f"p90={trail.get('p90', 0):.1f}, max={trail.get('max', 0):.1f}",
    ]

    lines += ["", "## Issues", ""]
    if report["issues"]["counts"]:
        for k, v in sorted(report["issues"]["counts"].items()):
            lines.append(f"- `{k}`: {v}")
    else:
        lines.append("No issues found.")

    chars = report["characters"]
    lines += [
        "",
        f"## Characters ({chars['unique_count']} unique)",
        "",
    ]
    unexp = chars["unexpected"]
    if unexp:
        lines.append("Unexpected / non-Kazakh-Cyrillic characters:")
        lines.append("")
        lines.append("| Char | Codepoint | Name | Count |")
        lines.append("|---|---|---|---:|")
        for row in unexp[:50]:
            ch_disp = repr(row["char"])
            lines.append(f"| `{ch_disp}` | {row['codepoint']} | {row['name']} | {row['count']} |")
    else:
        lines.append("No unexpected characters found.")

    lines += ["", "## License Files Found", ""]
    if report["license_files"]:
        for lf in report["license_files"]:
            lines.append(f"- `{lf['path']}`")
    else:
        lines.append("No license/README files found inside extracted directory.")

    return "\n".join(lines) + "\n"


def save_report(
    report: dict[str, Any], out_dir: Path, name: str = "kazakhtts2_analysis"
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{name}.json"
    md_path = out_dir / f"{name}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(format_report_markdown(report), encoding="utf-8")
    return json_path, md_path
