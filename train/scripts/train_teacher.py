"""Train the Teacher TTS model from a YAML config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ktts.paths import get_data_paths
from ktts.training.train_autoencoder import load_yaml_config
from ktts.training.train_teacher import train_teacher


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Voicebox-style DiT teacher model.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--run-name", required=True, help="Run name under KTTS_DATA/runs.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument("--teacher-dir", type=Path, default=None, help="Override data.teacher_dir.")
    parser.add_argument(
        "--autoencoder",
        type=Path,
        default=None,
        help="Override data.autoencoder_checkpoint (for val audio decoding).",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint.")
    parser.add_argument("--device", default=None, help="Device override (cuda, cpu).")
    parser.add_argument("--max-steps", type=int, default=None, help="Override training.max_steps.")
    parser.add_argument(
        "--decay-steps", type=int, default=None, help="Override training.decay_steps."
    )
    parser.add_argument(
        "--lr-schedule",
        choices=["cosine", "wsd"],
        default=None,
        help="Override training.lr_schedule.",
    )
    parser.add_argument(
        "--max-frames-per-batch",
        type=int,
        default=None,
        help="Override data.max_frames_per_batch.",
    )
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--val-interval", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    args = parser.parse_args()

    paths = get_data_paths(args.data_dir)
    config = load_yaml_config(args.config.expanduser().resolve())

    if args.teacher_dir is not None:
        config["data"]["teacher_dir"] = str(args.teacher_dir.expanduser().resolve())
    if args.autoencoder is not None:
        config["data"]["autoencoder_checkpoint"] = str(args.autoencoder.expanduser().resolve())
    if args.max_steps is not None:
        config["training"]["max_steps"] = args.max_steps
    if args.decay_steps is not None:
        config["training"]["decay_steps"] = args.decay_steps
    if args.lr_schedule is not None:
        config["training"]["lr_schedule"] = args.lr_schedule
    if args.max_frames_per_batch is not None:
        config["data"]["max_frames_per_batch"] = args.max_frames_per_batch
    if args.log_interval is not None:
        config["training"]["log_interval"] = args.log_interval
    if args.val_interval is not None:
        config["training"]["val_interval"] = args.val_interval
    if args.checkpoint_interval is not None:
        config["training"]["checkpoint_interval"] = args.checkpoint_interval

    run_dir = paths.runs / args.run_name
    summary = train_teacher(
        config=config,
        run_dir=run_dir,
        data_root=paths.root,
        resume=args.resume,
        device_str=args.device,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
