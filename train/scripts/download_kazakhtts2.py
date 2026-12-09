"""Download and extract KazakhTTS2 into KTTS_DATA/raw/kazakhtts2."""

from __future__ import annotations

import argparse
from pathlib import Path

from ktts.data.download import (
    HF_REPO_ID,
    download_kazakhtts2_parts,
    extract_multipart_targz,
)
from ktts.paths import get_data_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and extract KazakhTTS2.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument("--repo-id", default=HF_REPO_ID, help="Hugging Face dataset repo.")
    parser.add_argument("--skip-extract", action="store_true", help="Download archive parts only.")
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Extract already downloaded parts.",
    )
    parser.add_argument(
        "--delete-archives",
        action="store_true",
        help="Delete .part* archive files after successful extraction.",
    )
    args = parser.parse_args()

    if args.skip_extract and args.delete_archives:
        parser.error("--delete-archives cannot be used with --skip-extract")

    paths = get_data_paths(args.data_dir)
    archive_dir = paths.kazakhtts2_archives
    extract_dir = paths.kazakhtts2_raw

    if args.extract_only:
        part_paths = sorted(archive_dir.rglob("ISSAI_KazakhTTS2.tar.gz.part*"))
        if not part_paths:
            raise FileNotFoundError(f"No archive parts found in {archive_dir}")
    else:
        part_paths = download_kazakhtts2_parts(archive_dir=archive_dir, repo_id=args.repo_id)

    if not args.skip_extract:
        extract_multipart_targz(
            part_paths=part_paths,
            extract_dir=extract_dir,
            delete_archives=args.delete_archives,
        )
        print(f"Extracted KazakhTTS2 to {extract_dir}")
        if args.delete_archives:
            print(f"Deleted {len(part_paths)} archive parts.")
    else:
        print(f"Downloaded {len(part_paths)} archive parts to {archive_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
