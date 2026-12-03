#!/usr/bin/env python3
"""Stage 6a benchmark: batched decode scaling (forward pass only).

There is no scheduler yet, so this measures the mechanism, not the engine:
every row is prefilled together and then fed the same fixed token for N steps.
That isolates the weight-read sharing batching is supposed to buy, without
sampling or scheduling noise in the timing.

    python scripts/bench_batch.py models/Qwen3-0.6B
    python scripts/bench_batch.py models/Qwen3-0.6B --batch-sizes 1 2 4 8 16

Protocol matches the rest of bench/: 1 warmup, `--runs` measured runs, median.
Check the memory clock first -- a throttled GPU scales every number down.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.cache import BatchKVCache  # noqa: E402
from engine.config import ModelConfig  # noqa: E402
from engine.loader import load_weights  # noqa: E402
from engine.model import Model  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = (
    "An inference engine turns a trained neural network into generated text. "
    "Prefill fills the cache once; decode produces one token at a time. "
)


def build_prompt(tok: Tokenizer, n: int) -> list[int]:
    ids = tok.encode(SEED)
    while len(ids) < n:
        ids += ids
    return ids[:n]


def gpu_clocks() -> tuple[int | None, str | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.mem,pstate",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        mem, pstate = [part.strip() for part in out.split(",")]
        return int(mem), pstate
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, None


def measure(
    model: Model,
    prompt: torch.Tensor,
    batch: int,
    steps: int,
    warmup: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    capacity = prompt.shape[1] + steps + warmup + 8
    cache = BatchKVCache(
        model.config,
        max_batch_size=batch,
        max_seq_len=capacity,
        device=device,
        dtype=dtype,
    )
    for _ in range(batch):
        cache.add_slot()
    cache.set_rows(range(batch))

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    with torch.inference_mode():
        model(prompt.repeat(batch, 1), cache=cache, logits_to_keep=1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_s = time.perf_counter() - t0

    # A fixed token keeps sampling out of the measurement.
    nxt = torch.full((batch, 1), 100, dtype=torch.long, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(nxt, cache=cache, logits_to_keep=1)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(steps):
            model(nxt, cache=cache, logits_to_keep=1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        decode_s = time.perf_counter() - t0

    return {
        "batch": batch,
        "prefill_ms": prefill_s * 1000,
        "prefill_tps": prompt.shape[1] * batch / prefill_s,
        "ms_per_step": decode_s / steps * 1000,
        "aggregate_tps": batch * steps / decode_s,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--prompt-tokens", type=int, default=128)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = ModelConfig.from_pretrained(args.model_dir)
    tok = Tokenizer(args.model_dir)
    device = torch.device(args.device)
    prompt = torch.tensor(
        [build_prompt(tok, args.prompt_tokens)], device=device
    )
    dtype = getattr(torch, args.dtype)

    t0 = time.perf_counter()
    weights = load_weights(args.model_dir, device=device, dtype=args.dtype)
    model = Model(weights)
    if device.type == "cuda":
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t0

    mem_clock, pstate = gpu_clocks()
    if mem_clock is not None and mem_clock < 3000:
        print(
            f"WARNING: memory clock is {mem_clock} MHz ({pstate}); "
            "absolute numbers will be scaled down. Ratios remain useful.",
            file=sys.stderr,
        )

    rows = []
    base_tps: float | None = None
    for batch in args.batch_sizes:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        runs = [
            measure(
                model, prompt, batch, args.steps, args.warmup, device, dtype
            )
            for _ in range(args.runs)
        ]
        med = statistics.median
        row = {
            "batch": batch,
            "prefill_ms": med([r["prefill_ms"] for r in runs]),
            "prefill_tps": med([r["prefill_tps"] for r in runs]),
            "ms_per_step": med([r["ms_per_step"] for r in runs]),
            "aggregate_tps": med([r["aggregate_tps"] for r in runs]),
        }
        if base_tps is None:
            base_tps = row["aggregate_tps"]
        row["speedup"] = row["aggregate_tps"] / base_tps
        row["peak_vram_gib"] = (
            torch.cuda.max_memory_allocated() / 1024**3
            if device.type == "cuda"
            else 0.0
        )
        rows.append(row)

        print(
            f"  B={batch:<2}  prefill {row['prefill_tps']:7.0f} tok/s  "
            f"decode {row['ms_per_step']:6.2f} ms/step  "
            f"aggregate {row['aggregate_tps']:7.1f} tok/s  "
            f"({row['speedup']:.2f}x)"
        )

    payload = {
        "model": cfg.model_id,
        "stage": "6a",
        "implementation": "ours",
        "scope": "batched forward only (no scheduler)",
        "dtype": args.dtype,
        "device": args.device,
        "prompt_tokens": args.prompt_tokens,
        "decode_steps": args.steps,
        "sampling": "none (fixed token)",
        "runs": args.runs,
        "mem_clock_mhz": mem_clock,
        "pstate": pstate,
        "batches": rows,
    }
    out = ROOT / "bench" / "results" / f"ours_stage6a_{cfg.model_id}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"\n  load {load_s:.2f} s   saved -> {out}")


if __name__ == "__main__":
    main()
