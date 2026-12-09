"""Download, inspect, and preprocess HiFi-TTS (OpenSLR 109)."""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import soundfile as sf
from tqdm import tqdm

from ktts.data.download import MultiPartReader, _safe_extract_member
from ktts.data.prepare import (
    PrepareConfig,
    process_audio_file,
    resolve_stored_path,
    write_jsonl,
)

HIFITTS_URL = "https://www.openslr.org/resources/109/hi_fi_tts_v0.tar.gz"
HIFITTS_ARCHIVE_NAME = "hi_fi_tts_v0.tar.gz"
_MANIFEST_RE = re.compile(
    r"^(?P<speaker>.+)_manifest_(?P<subset>clean|other)_(?P<split>train|dev|test)\.json$"
)


@dataclass(frozen=True)
class HiFiTTSEntry:
    utt_id: str
    speaker: str
    split: str
    subset: str
    audio_path: Path
    text: str


def _remote_content_length(url: str, timeout: int = 30) -> int | None:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        length = resp.headers.get("Content-Length")
        return int(length) if length is not None else None


def _download_hifitts_parallel(
    archive_path: Path,
    url: str,
    remote_total: int,
    connections: int,
    show_progress: bool,
    part_size: int = 32 * 1024 * 1024,
    read_size: int = 512 * 1024,
    max_retries: int = 8,
    timeout: int = 60,
) -> Path:
    """Parallel HTTP Range downloader using os.pwrite and a JSON state file for resume."""
    state_path = archive_path.with_suffix(archive_path.suffix + ".state.json")
    num_parts = (remote_total + part_size - 1) // part_size
    completed: set[int] = set()

    if state_path.exists():
        saved = json.loads(state_path.read_text(encoding="utf-8"))
        if saved.get("total") == remote_total and saved.get("part_size") == part_size:
            completed = set(int(i) for i in saved.get("completed", []))
    elif archive_path.exists():
        # Preserve contiguous prefix already downloaded by a single-stream run
        existing = archive_path.stat().st_size
        if existing == remote_total:
            return archive_path
        if existing > remote_total:
            archive_path.unlink()
            existing = 0
        completed = set(range(existing // part_size))

    fd = os.open(str(archive_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        os.ftruncate(fd, remote_total)
        done_bytes = sum(
            min(part_size, remote_total - idx * part_size) for idx in completed
        )
        pending = [i for i in range(num_parts) if i not in completed]
        if not pending:
            state_path.unlink(missing_ok=True)
            return archive_path

        lock = threading.Lock()
        pbar = (
            tqdm(
                total=remote_total,
                initial=done_bytes,
                unit="B",
                unit_scale=True,
                desc=f"Downloading HiFi-TTS ({connections}x)",
            )
            if show_progress
            else None
        )

        def _save_state() -> None:
            tmp = state_path.with_suffix(".tmp")
            payload = {
                "total": remote_total,
                "part_size": part_size,
                "completed": sorted(completed),
            }
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, state_path)

        def _fetch_part(part_idx: int) -> None:
            start = part_idx * part_size
            end = min(remote_total - 1, start + part_size - 1)
            expected = end - start + 1
            for attempt in range(max_retries):
                offset = start
                written = 0
                try:
                    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        if getattr(resp, "status", 200) != 206:
                            raise RuntimeError("Server did not honor Range request")
                        while True:
                            buf = resp.read(read_size)
                            if not buf:
                                break
                            os.pwrite(fd, buf, offset)
                            n = len(buf)
                            offset += n
                            written += n
                            if pbar is not None:
                                with lock:
                                    pbar.update(n)
                    if written != expected:
                        raise OSError(f"Short read on part {part_idx}: {written}/{expected}")
                    with lock:
                        completed.add(part_idx)
                        _save_state()
                    return
                except (urllib.error.URLError, TimeoutError, OSError):
                    if pbar is not None and written > 0:
                        with lock:
                            pbar.update(-written)
                    if attempt + 1 >= max_retries:
                        raise
                    time.sleep(min(20, 2**attempt))

        try:
            with ThreadPoolExecutor(max_workers=connections) as ex:
                futures = [ex.submit(_fetch_part, idx) for idx in pending]
                for fut in as_completed(futures):
                    fut.result()
        finally:
            if pbar is not None:
                pbar.close()
    finally:
        os.close(fd)

    state_path.unlink(missing_ok=True)
    return archive_path


def download_hifitts(
    archive_dir: Path,
    url: str = HIFITTS_URL,
    show_progress: bool = True,
    chunk_size: int = 1024 * 1024,
    max_retries: int = 8,
    timeout: int = 60,
    connections: int = 1,
) -> Path:
    """Download HiFi-TTS tar.gz with HTTP Range resume support."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_path = archive_dir / HIFITTS_ARCHIVE_NAME
    remote_total = _remote_content_length(url, timeout=timeout)

    if connections > 1 and remote_total is not None and hasattr(os, "pwrite"):
        return _download_hifitts_parallel(
            archive_path=archive_path,
            url=url,
            remote_total=remote_total,
            connections=connections,
            show_progress=show_progress,
            max_retries=max_retries,
            timeout=timeout,
        )

    for attempt in range(max_retries):
        existing = archive_path.stat().st_size if archive_path.exists() else 0
        if remote_total is not None and existing == remote_total:
            return archive_path
        if remote_total is not None and existing > remote_total:
            archive_path.unlink()
            existing = 0

        headers: dict[str, str] = {}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status == 206:
                    mode = "ab"
                    initial = existing
                    content_len = resp.headers.get("Content-Length")
                    total = (
                        existing + int(content_len)
                        if content_len is not None
                        else remote_total
                    )
                else:
                    mode = "wb"
                    initial = 0
                    content_len = resp.headers.get("Content-Length")
                    total = int(content_len) if content_len is not None else remote_total

                pbar = (
                    tqdm(
                        total=total,
                        initial=initial,
                        unit="B",
                        unit_scale=True,
                        desc="Downloading HiFi-TTS",
                    )
                    if show_progress
                    else None
                )
                try:
                    with archive_path.open(mode) as fh:
                        while True:
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            fh.write(chunk)
                            if pbar is not None:
                                pbar.update(len(chunk))
                finally:
                    if pbar is not None:
                        pbar.close()

            final_size = archive_path.stat().st_size
            if remote_total is None or final_size >= remote_total:
                return archive_path
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and remote_total is not None and existing == remote_total:
                return archive_path
            if attempt + 1 >= max_retries:
                raise
            time.sleep(min(30, 2 ** attempt))
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt + 1 >= max_retries:
                raise
            time.sleep(min(30, 2 ** attempt))

    return archive_path


def extract_hifitts_archive(
    archive_path: Path,
    extract_dir: Path,
    show_progress: bool = True,
    delete_archives: bool = False,
) -> Path:
    """Stream-extract HiFi-TTS .tar.gz with path traversal protection."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = archive_path.stat().st_size
    pbar = (
        tqdm(total=total_bytes, unit="B", unit_scale=True, desc="Extracting HiFi-TTS")
        if show_progress
        else None
    )
    try:
        with MultiPartReader([archive_path], progress=pbar) as raw_reader:
            buffered = io.BufferedReader(raw_reader, buffer_size=4 * 1024 * 1024)
            with tarfile.open(fileobj=buffered, mode="r|gz") as tar:
                for member in tar:
                    _safe_extract_member(tar, member, extract_dir)
    finally:
        if pbar is not None:
            pbar.close()

    if delete_archives:
        archive_path.unlink(missing_ok=True)
    return extract_dir


def find_hifitts_root(raw_dir: Path) -> Path:
    """Locate the directory containing HiFi-TTS *_manifest_*.json files."""
    if list(raw_dir.glob("*_manifest_*.json")):
        return raw_dir
    for child in sorted(raw_dir.iterdir()):
        if child.is_dir() and list(child.glob("*_manifest_*.json")):
            return child
    raise FileNotFoundError(f"No HiFi-TTS manifest files (*_manifest_*.json) found under {raw_dir}")


def _make_utt_id(speaker: str, audio_filepath: str) -> str:
    rel = Path(audio_filepath)
    parts = list(rel.with_suffix("").parts)
    if parts and parts[0] == "audio":
        parts = parts[1:]
    if parts and parts[0] == speaker:
        parts = parts[1:]
    stem = "_".join(parts) if parts else rel.stem
    return f"{speaker}_{stem}"


def discover_hifitts(
    raw_dir: Path,
    subsets: tuple[str, ...] = ("clean",),
) -> list[HiFiTTSEntry]:
    """Read native HiFi-TTS JSONL manifests for the requested subsets."""
    root = find_hifitts_root(raw_dir)
    allowed_subsets = set(subsets)
    entries: list[HiFiTTSEntry] = []

    for mf_path in sorted(root.glob("*_manifest_*.json")):
        match = _MANIFEST_RE.match(mf_path.name)
        if not match:
            continue
        speaker = match.group("speaker")
        subset = match.group("subset")
        split = match.group("split")
        if subset not in allowed_subsets:
            continue

        with mf_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                audio_rel = rec["audio_filepath"]
                text = rec.get("text")
                if text is None:
                    text = rec.get("text_normalized", "")
                entries.append(
                    HiFiTTSEntry(
                        utt_id=_make_utt_id(speaker, audio_rel),
                        speaker=speaker,
                        split=split,
                        subset=subset,
                        audio_path=root / audio_rel,
                        text=str(text),
                    )
                )
    return entries


def inspect_hifitts(raw_dir: Path, sample_audio_check: int = 20) -> dict[str, Any]:
    """Summarize HiFi-TTS manifest layout, clean/other hours, and audio format."""
    root = find_hifitts_root(raw_dir)
    manifest_files = sorted(root.glob("*_manifest_*.json"))
    subset_stats: dict[str, dict[str, Any]] = {}
    audio_formats: Counter[str] = Counter()
    checked = 0

    for mf_path in manifest_files:
        match = _MANIFEST_RE.match(mf_path.name)
        if not match:
            continue
        speaker = match.group("speaker")
        subset = match.group("subset")
        split = match.group("split")

        sub = subset_stats.setdefault(
            subset,
            {
                "entries": 0,
                "hours": 0.0,
                "splits": defaultdict(lambda: {"entries": 0, "hours": 0.0}),
                "speakers": defaultdict(lambda: {"entries": 0, "hours": 0.0}),
            },
        )

        with mf_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                dur_h = float(rec.get("duration", 0.0)) / 3600.0
                sub["entries"] += 1
                sub["hours"] += dur_h
                sub["splits"][split]["entries"] += 1
                sub["splits"][split]["hours"] += dur_h
                sub["speakers"][speaker]["entries"] += 1
                sub["speakers"][speaker]["hours"] += dur_h

                if checked < sample_audio_check:
                    audio_p = root / rec["audio_filepath"]
                    if audio_p.exists():
                        info = sf.info(str(audio_p))
                        key = f"{info.format}/{info.subtype}/{info.samplerate}Hz/{info.channels}ch"
                        audio_formats[key] += 1
                        checked += 1

    formatted_subsets: dict[str, Any] = {}
    for subset, data in sorted(subset_stats.items()):
        formatted_subsets[subset] = {
            "entries": data["entries"],
            "hours": round(data["hours"], 4),
            "splits": {
                sp: {"entries": v["entries"], "hours": round(v["hours"], 4)}
                for sp, v in sorted(data["splits"].items())
            },
            "speakers": {
                spk: {"entries": v["entries"], "hours": round(v["hours"], 4)}
                for spk, v in sorted(data["speakers"].items())
            },
        }

    return {
        "root": str(root),
        "manifest_count": len(manifest_files),
        "manifest_examples": [p.name for p in manifest_files[:10]],
        "subsets": formatted_subsets,
        "sampled_audio_formats": dict(audio_formats),
    }


def _process_hifitts_one(
    task: tuple[HiFiTTSEntry, Path, Path | None, PrepareConfig],
) -> tuple[dict[str, Any] | None, str | None, bool]:
    entry, out_audio_dir, rel_base, cfg = task
    if not entry.audio_path.exists():
        return None, "missing_audio", False

    wav_path = out_audio_dir / entry.speaker / f"{entry.utt_id}.wav"
    audio_result, audio_err = process_audio_file(entry.audio_path, wav_path, cfg)
    if audio_result is None:
        return None, audio_err or "audio_read_error", False

    num_samples, duration, peak_limited = audio_result
    stored_path = resolve_stored_path(wav_path, rel_base)
    record = {
        "utt_id": entry.utt_id,
        "speaker": entry.speaker,
        "split": entry.split,
        "subset": entry.subset,
        "audio_path": stored_path,
        "sample_rate": cfg.target_sr,
        "num_samples": num_samples,
        "duration": round(duration, 4),
        "text": entry.text,
        "peak_limited": peak_limited,
    }
    return record, None, peak_limited


def prepare_hifitts(
    raw_dir: Path,
    processed_dir: Path,
    manifests_dir: Path,
    rel_base: Path | None = None,
    config: PrepareConfig | None = None,
    workers: int = 4,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Preprocess HiFi-TTS clean subset into 24 kHz wavs and native train/dev/test manifests."""
    cfg = config or PrepareConfig()
    entries = discover_hifitts(raw_dir, subsets=("clean",))
    if not entries:
        raise FileNotFoundError(f"No HiFi-TTS clean manifest entries found under {raw_dir}")

    processed_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(e, processed_dir, rel_base, cfg) for e in entries]
    if workers > 1 and len(tasks) > 64:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            it = ex.map(_process_hifitts_one, tasks, chunksize=16)
            if show_progress:
                it = tqdm(it, total=len(tasks), desc="Preparing HiFi-TTS (clean)")
            outcomes = list(it)
    else:
        it = (_process_hifitts_one(t) for t in tasks)
        if show_progress:
            it = tqdm(it, total=len(tasks), desc="Preparing HiFi-TTS (clean)")
        outcomes = list(it)

    by_speaker_split: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"train": [], "dev": [], "test": []}
    )
    all_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    drop_counts: Counter[str] = Counter()
    drop_by_speaker: dict[str, Counter[str]] = defaultdict(Counter)
    peak_limited_count = 0
    kept_total = 0
    total_duration = 0.0

    for entry, (rec, drop_reason, peak_limited) in zip(entries, outcomes, strict=True):
        if rec is not None:
            kept_total += 1
            total_duration += rec["duration"]
            if peak_limited:
                peak_limited_count += 1
            by_speaker_split[entry.speaker][entry.split].append(rec)
            all_by_split[entry.split].append(rec)
        elif drop_reason is not None:
            drop_counts[drop_reason] += 1
            drop_by_speaker[entry.speaker][drop_reason] += 1

    speaker_stats: dict[str, Any] = {}
    for spk in sorted(by_speaker_split):
        spk_dir = manifests_dir / spk
        splits = by_speaker_split[spk]
        for split_name in ("train", "dev", "test"):
            recs = sorted(splits[split_name], key=lambda r: r["utt_id"])
            write_jsonl(recs, spk_dir / f"{split_name}.jsonl")
        spk_all = splits["train"] + splits["dev"] + splits["test"]
        speaker_stats[spk] = {
            "train": len(splits["train"]),
            "dev": len(splits["dev"]),
            "test": len(splits["test"]),
            "hours": round(sum(r["duration"] for r in spk_all) / 3600.0, 4),
        }

    all_dir = manifests_dir / "all"
    split_stats: dict[str, Any] = {}
    for split_name in ("train", "dev", "test"):
        recs = sorted(all_by_split[split_name], key=lambda r: r["utt_id"])
        write_jsonl(recs, all_dir / f"{split_name}.jsonl")
        split_stats[split_name] = {
            "entries": len(recs),
            "hours": round(sum(r["duration"] for r in recs) / 3600.0, 4),
        }

    summary = {
        "config": asdict(cfg),
        "subset": "clean",
        "raw_entries": len(entries),
        "kept_entries": kept_total,
        "dropped_entries": len(entries) - kept_total,
        "dropped_by_reason": dict(sorted(drop_counts.items())),
        "dropped_by_speaker": {
            spk: dict(sorted(counts.items())) for spk, counts in sorted(drop_by_speaker.items())
        },
        "peak_limited_entries": peak_limited_count,
        "total_hours": round(total_duration / 3600.0, 4),
        "splits": split_stats,
        "speakers": speaker_stats,
    }
    (manifests_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
