#!/usr/bin/env python3
"""Stage 0b: measure what this GPU can actually do.

Spec sheets lie, and laptops throttle.  Before we trust a roofline model we
measure the two constants it depends on:

    memory bandwidth   (GB/s)  -> decode ceiling = bandwidth / weight_bytes
    compute            (TFLOPS) -> prefill ceiling

If measured bandwidth is far below spec, every performance conclusion changes,
so we find out now instead of after building an engine.

Usage:
    python scripts/bench_hardware.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

MIB = 1024**2


def timed(fn, iters: int, warmup: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")

    dev = torch.device("cuda")
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory

    print("=" * 64)
    print(f"  {name}")
    print(f"  VRAM {total/1024**3:.2f} GiB   torch {torch.__version__}")
    print("=" * 64)

    # ---- copy: read + write ------------------------------------------------
    n = 256 * MIB
    x = torch.empty(n, device=dev, dtype=torch.uint8)
    y = torch.empty_like(x)
    t = timed(lambda: y.copy_(x), 30)
    copy_bw = 2 * n / t / 1e9

    # ---- read-only: reduction ---------------------------------------------
    xf = torch.empty(n // 4, device=dev, dtype=torch.float32).fill_(1.0)
    t = timed(lambda: xf.sum(), 30)
    read_bw = (n // 4) * 4 / t / 1e9

    # ---- compute -----------------------------------------------------------
    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    t = timed(lambda: a @ b, 50)
    tflops = 2 * 4096**3 / t / 1e12

    # ---- the shape decode actually runs: GEMV ------------------------------
    v = torch.randn(1, 1024, device=dev, dtype=torch.bfloat16)
    w = torch.randn(2048, 1024, device=dev, dtype=torch.bfloat16)
    t = timed(lambda: v @ w.T, 500)
    gemv_us = t * 1e6

    print(f"  copy (read+write)     {copy_bw:8.1f} GB/s")
    print(f"  read-only reduction   {read_bw:8.1f} GB/s")
    print(f"  bf16 GEMM 4096^3      {tflops:8.1f} TFLOPS")
    print(f"  GEMV 1024->2048       {gemv_us:8.1f} us")

    # ---- what that means for our model ------------------------------------
    weights_bytes = 596_000_000 * 2  # Qwen3-0.6B bf16
    bw = min(copy_bw, read_bw)
    print("\n  decode ceiling for Qwen3-0.6B (bf16):")
    print(f"    {weights_bytes/1e9:.2f} GB of weights / {bw:.1f} GB/s "
          f"= {bw*1e9/weights_bytes:.1f} tok/s")

    spec_bw = 192.0
    if bw < 0.4 * spec_bw:
        print(
            f"\n  !! measured bandwidth is {bw/spec_bw*100:.0f}% of the ~{spec_bw:.0f} GB/s "
            "this GPU is specified for.\n"
            "     Check the power adapter (use the barrel jack, not USB-C), the\n"
            "     laptop power profile, and the GPU clock state:\n"
            "       nvidia-smi --query-gpu=clocks.sm,clocks.mem,pstate --format=csv\n"
            "     A memory clock stuck well below 'Max Clocks -> Memory' means the\n"
            "     EC is power-limiting the GPU; no kernel change will fix it."
        )

    out = Path(__file__).resolve().parent.parent / "bench" / "results" / "hardware.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "device": name,
                "vram_gib": total / 1024**3,
                "copy_gbs": copy_bw,
                "read_gbs": read_bw,
                "bf16_tflops": tflops,
                "gemv_us": gemv_us,
                "decode_ceiling_tps_0p6b": bw * 1e9 / weights_bytes,
            },
            indent=2,
        )
    )
    print(f"\n  saved -> {out}")


if __name__ == "__main__":
    main()
