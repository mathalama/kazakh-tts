"""Verify Python, PyTorch, CUDA, bf16 matmul, and KTTS_DATA."""

from __future__ import annotations

import os
import platform
import sys
import time

import torch

from ktts.paths import ENV_DATA_DIR


def main() -> int:
    print(f"Python:  {platform.python_version()} ({sys.executable})")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA compiled: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    data_dir = os.environ.get(ENV_DATA_DIR)
    print(f"{ENV_DATA_DIR}: {data_dir or '(not set)'}")

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available.", file=sys.stderr)
        return 1

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    vram_gb = props.total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"GPU:     {props.name} ({vram_gb:.2f} GiB, cc {props.major}.{props.minor})")
    print(f"bf16 supported: {bf16_ok}")

    if not bf16_ok:
        print("ERROR: GPU does not support bf16.", file=sys.stderr)
        return 1

    # Smoke test bf16 matmul on GPU
    n = 2048
    a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c = a @ b
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    if not torch.isfinite(c).all():
        print("ERROR: bf16 matmul produced non-finite values.", file=sys.stderr)
        return 1

    print(f"bf16 matmul ({n}x{n}): ok ({dt_ms:.2f} ms, mean={c.float().mean().item():.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
