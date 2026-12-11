"""Score a completed blind A/B listening test with a two-sided binomial test."""

from __future__ import annotations

import argparse
from pathlib import Path

from ktts.eval.audit import score_blind_ab


def main() -> int:
    parser = argparse.ArgumentParser(description="Score blind A/B listening answers.")
    parser.add_argument("--dir", type=Path, required=True, help="Blind A/B test directory.")
    args = parser.parse_args()

    res = score_blind_ab(args.dir.expanduser().resolve())
    print(f"A ({res['a_dir']}): {res['wins_a']}")
    print(f"B ({res['b_dir']}): {res['wins_b']}")
    print(f"Answered: {res['answered']} / {res['total_trials']}")
    print(f"Two-sided binomial p = {res['p_value']:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
