"""Download and stream-extract KazakhTTS2 from Hugging Face."""

from __future__ import annotations

import contextlib
import io
import tarfile
from collections.abc import Iterable, Sequence
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files
from tqdm import tqdm

HF_REPO_ID = "issai/KazakhTTS"
PARTS_PREFIX = "ISSAI_KazakhTTS2_by_parts/ISSAI_KazakhTTS2.tar.gz.part"


class MultiPartReader(io.RawIOBase):
    """Read a sequence of split archive files sequentially without concatenating on disk."""

    def __init__(self, paths: Sequence[Path], progress: tqdm | None = None) -> None:
        if not paths:
            raise ValueError("paths must not be empty")
        self._paths = list(paths)
        self._idx = 0
        self._fh = self._paths[0].open("rb")
        self._progress = progress

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        if self._fh is None:
            return 0
        while True:
            n = self._fh.readinto(b)
            if n:
                if self._progress is not None:
                    self._progress.update(n)
                return n
            self._fh.close()
            self._idx += 1
            if self._idx >= len(self._paths):
                self._fh = None
                return 0
            self._fh = self._paths[self._idx].open("rb")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        super().close()


def list_kazakhtts2_parts(repo_id: str = HF_REPO_ID) -> list[str]:
    """Return sorted list of KazakhTTS2 split archive paths in the HF repo."""
    files = list_repo_files(repo_id=repo_id, repo_type="dataset")
    parts = sorted(f for f in files if f.startswith(PARTS_PREFIX))
    if not parts:
        raise RuntimeError(f"No KazakhTTS2 archive parts found in {repo_id}")
    return parts


def download_kazakhtts2_parts(
    archive_dir: Path,
    repo_id: str = HF_REPO_ID,
    parts: Iterable[str] | None = None,
) -> list[Path]:
    """Download KazakhTTS2 archive parts and repo README into archive_dir."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    part_names = list(parts) if parts is not None else list_kazakhtts2_parts(repo_id)

    # Also grab README.md for license / citation reference
    with contextlib.suppress(Exception):
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename="README.md",
            local_dir=str(archive_dir),
        )

    local_paths: list[Path] = []
    for filename in part_names:
        print(f"Downloading {filename} ...")
        downloaded = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=filename,
            local_dir=str(archive_dir),
        )
        local_paths.append(Path(downloaded))
    return local_paths


def _safe_extract_member(tar: tarfile.TarFile, member: tarfile.TarInfo, dest: Path) -> None:
    dest_resolved = dest.resolve()
    target = (dest / member.name).resolve()
    if not str(target).startswith(str(dest_resolved) + "/") and target != dest_resolved:
        raise ValueError(f"Unsafe tar member path: {member.name}")
    tar.extract(member, path=dest, set_attrs=False)


def extract_multipart_targz(
    part_paths: Sequence[Path],
    extract_dir: Path,
    show_progress: bool = True,
    delete_archives: bool = False,
) -> Path:
    """Stream-extract split .tar.gz.part* files into extract_dir."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = sum(p.stat().st_size for p in part_paths)
    pbar = (
        tqdm(total=total_bytes, unit="B", unit_scale=True, desc="Extracting KazakhTTS2")
        if show_progress
        else None
    )
    try:
        with MultiPartReader(part_paths, progress=pbar) as raw_reader:
            buffered = io.BufferedReader(raw_reader, buffer_size=4 * 1024 * 1024)
            with tarfile.open(fileobj=buffered, mode="r|gz") as tar:
                for member in tar:
                    _safe_extract_member(tar, member, extract_dir)
    finally:
        if pbar is not None:
            pbar.close()

    if delete_archives:
        for p in part_paths:
            p.unlink(missing_ok=True)
    return extract_dir
