"""Export the encoder weights and metadata from an autoencoder checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ktts.training.train_autoencoder import export_encoder_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description="Export audio encoder from an AE checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to autoencoder checkpoint (.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path for exported encoder (.pt).",
    )
    args = parser.parse_args()

    info = export_encoder_checkpoint(
        checkpoint_path=args.checkpoint.expanduser().resolve(),
        output_path=args.output.expanduser().resolve(),
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
