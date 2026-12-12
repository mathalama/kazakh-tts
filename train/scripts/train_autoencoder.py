"""Train the VAE + GAN audio autoencoder from a YAML config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ktts.paths import get_data_paths
from ktts.training.train_autoencoder import load_yaml_config, train_autoencoder


def main() -> int:
    parser = argparse.ArgumentParser(description="Train audio autoencoder.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--run-name", required=True, help="Run directory name under KTTS_DATA/runs."
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument(
        "--resume", action="store_true", help="Resume from latest checkpoint in run dir."
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Initialize G/MPD/MRD, optimizer states, and step from an existing checkpoint.",
    )
    parser.add_argument("--device", default=None, help="Device override (e.g. cuda, cpu).")
    parser.add_argument("--max-steps", type=int, default=None, help="Override training.max_steps.")
    parser.add_argument(
        "--decay-steps", type=int, default=None, help="Override training.decay_steps."
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override data.batch_size.")
    parser.add_argument(
        "--disc-start-step", type=int, default=None, help="Override loss.disc_start_step."
    )
    parser.add_argument(
        "--disc-segment-samples",
        type=int,
        default=None,
        help="Override loss.disc_segment_samples.",
    )
    parser.add_argument(
        "--log-interval", type=int, default=None, help="Override training.log_interval."
    )
    parser.add_argument(
        "--val-interval", type=int, default=None, help="Override training.val_interval."
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help="Override training.checkpoint_interval.",
    )
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        default=None,
        help="Freeze encoder weights (train decoder and discriminators only).",
    )
    args = parser.parse_args()

    paths = get_data_paths(args.data_dir)
    config = load_yaml_config(args.config.expanduser().resolve())

    if args.max_steps is not None:
        config["training"]["max_steps"] = args.max_steps
    if args.decay_steps is not None:
        config["training"]["decay_steps"] = args.decay_steps
    if args.batch_size is not None:
        config["data"]["batch_size"] = args.batch_size
    if args.disc_start_step is not None:
        config["loss"]["disc_start_step"] = args.disc_start_step
    if args.disc_segment_samples is not None:
        config["loss"]["disc_segment_samples"] = args.disc_segment_samples
    if args.log_interval is not None:
        config["training"]["log_interval"] = args.log_interval
    if args.val_interval is not None:
        config["training"]["val_interval"] = args.val_interval
    if args.checkpoint_interval is not None:
        config["training"]["checkpoint_interval"] = args.checkpoint_interval
    if args.freeze_encoder:
        config["training"]["freeze_encoder"] = True

    run_dir = paths.runs / args.run_name
    init_from = args.init_from.expanduser().resolve() if args.init_from is not None else None
    summary = train_autoencoder(
        config=config,
        run_dir=run_dir,
        data_root=paths.root,
        resume=args.resume,
        init_from=init_from,
        device_str=args.device,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
