#!/usr/bin/env python3
"""Stage 2 benchmark: our naive forward pass, no KV cache.

The point is not to win -- it is to show *why* stage 3 exists.  Decode here
re-runs the entire prefix for every new token, so per-step latency grows
linearly and total work grows quadratically.

    python scripts/bench_ours.py models/Qwen3-0.6B
    python scripts/bench_ours.py models/Qwen3-0.6B --new-tokens 32
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.config import ModelConfig  # noqa: E402
from engine.loader import load_weights  # noqa: E402
from engine.model import Model  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = (
    "An inference engine is the software that turns a trained neural network into "
    "generated text. It has two jobs that look nothing alike. The first is prefill: "
    "take the whole prompt, run it through the network once, and fill a cache with "
    "the intermediate attention state. The second is decode: produce one token at a "
    "time, reusing that cache. "
)


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def build_prompt(tok: Tokenizer, n: int) -> list[int]:
    ids = tok.encode(SEED)
    while len(ids) < n:
        ids += ids
    return ids[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--new-tokens", type=int, default=16, help="naive decode is O(n^2)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = ModelConfig.from_pretrained(args.model_dir)
    tok = Tokenizer(args.model_dir)
    prompt = torch.tensor([build_prompt(tok, args.prompt_tokens)], device=args.device)

    t0 = time.perf_counter()
    weights = load_weights(args.model_dir, device=args.device, dtype=args.dtype)
    model = Model(weights)
    sync()
    load_s = time.perf_counter() - t0

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ---- prefill ----------------------------------------------------------
    with torch.inference_mode():
        model(prompt)  # warmup
        sync()
        t = time.perf_counter()
        model(prompt)
        sync()
        prefill_s = time.perf_counter() - t

    # ---- naive decode: recompute the whole prefix every step --------------
    seq = prompt.clone()
    step_times: list[float] = []
    with torch.inference_mode():
        for _ in range(args.new_tokens):
            sync()
            t = time.perf_counter()
            logits = model(seq)
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
            sync()
            step_times.append(time.perf_counter() - t)

    peak = torch.cuda.max_memory_allocated() / 1024**3 if args.device == "cuda" else 0.0

    print("=" * 64)
    print(f"  ours (stage 2, no cache): {cfg.model_id}  {args.dtype} on {args.device}")
    print("=" * 64)
    print(f"  load                 {load_s:8.2f} s")
    print(f"  prefill              {args.prompt_tokens / prefill_s:8.1f} tok/s "
          f"({prefill_s*1000:.0f} ms for {args.prompt_tokens} tokens)")
    print(f"  naive decode         {1/statistics.median(step_times):8.1f} tok/s (median step)")
    print(f"  first step           {step_times[0]*1000:8.1f} ms")
    print(f"  last step            {step_times[-1]*1000:8.1f} ms  "
          f"({step_times[-1]/step_times[0]:.2f}x slower than the first)")
    if args.device == "cuda":
        print(f"  peak VRAM            {peak:8.2f} GiB")

    hf_path = ROOT / "bench" / "results" / f"hf_baseline_{cfg.model_id}.json"
    if hf_path.exists():
        hf = json.loads(hf_path.read_text())["median"]
        print("\n  vs HuggingFace (with KV cache, from stage 0):")
        print(f"    prefill   {hf['prefill_tps']:8.1f} tok/s   "
              f"(ours {args.prompt_tokens/prefill_s:.1f})")
        print(f"    decode    {hf['decode_tps']:8.1f} tok/s   "
              f"(ours {1/statistics.median(step_times):.1f})")

    out = ROOT / "bench" / "results" / f"ours_stage2_{cfg.model_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": cfg.model_id,
        "stage": 2,
        "implementation": "ours",
        "dtype": args.dtype,
        "prompt_tokens": args.prompt_tokens,
        "prefill_tps": args.prompt_tokens / prefill_s,
        "naive_decode_tps": 1 / statistics.median(step_times),
        "step_ms": [t * 1000 for t in step_times],
        "peak_vram_gib": peak,
    }, indent=2))
    print(f"\n  saved -> {out}")


if __name__ == "__main__":
    main()
