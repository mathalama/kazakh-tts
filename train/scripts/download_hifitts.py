"""Download and extract HiFi-TTS (OpenSLR 109) into KTTS_DATA/raw/hifitts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ktts.data.hifitts import (
    HIFITTS_ARCHIVE_NAME,
    HIFITTS_URL,
    download_hifitts,
    extract_hifitts_archive,
    inspect_hifitts,
)
from ktts.paths import get_data_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and extract HiFi-TTS.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument("--url", default=HIFITTS_URL, help="Archive URL.")
    parser.add_argument(
        "--connections",
        type=int,
        default=8,
        help="Number of parallel HTTP Range connections (default: 8).",
    )
    parser.add_argument("--skip-extract", action="store_true", help="Download archive only.")
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Extract already downloaded archive.",
    )
    parser.add_argument(
        "--delete-archives",
        action="store_true",
        help="Delete downloaded archive after successful extraction.",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print dataset structure summary after extraction.",
    )
    args = parser.parse_args()

    if args.skip_extract and args.delete_archives:
        parser.error("--delete-archives cannot be used with --skip-extract")

    paths = get_data_paths(args.data_dir)
    archive_dir = paths.hifitts_archives
    extract_dir = paths.hifitts_raw

    if args.extract_only:
        archive_path = archive_dir / HIFITTS_ARCHIVE_NAME
        if not archive_path.exists():
            raise FileNotFoundError(f"Archive not found: {archive_path}")
    else:
        archive_path = download_hifitts(
            archive_dir=archive_dir,
            url=args.url,
            connections=args.connections,
        )

    if not args.skip_extract:
        extract_hifitts_archive(
            archive_path=archive_path,
            extract_dir=extract_dir,
            delete_archives=args.delete_archives,
        )
        print(f"Extracted HiFi-TTS to {extract_dir}")
        if args.delete_archives:
            print(f"Deleted archive: {archive_path}")
        if args.inspect:
            info = inspect_hifitts(extract_dir)
            print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print(f"Downloaded HiFi-TTS archive to {archive_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
