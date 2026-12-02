#!/usr/bin/env python3
"""Stage 5 benchmark: the full generation loop, end to end.

Uses the same 512-token prompt and 1-warmup / 3-run protocol as the stage 2/3
benchmark, so the numbers are comparable with the scoreboard:

    python scripts/bench_generate.py models/Qwen3-0.6B
    python scripts/bench_generate.py models/Qwen3-0.6B \
        --new-tokens 128 --temperature 0.6 --seed 0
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
from engine.generate import GenerationConfig, generate  # noqa: E402
from engine.loader import load_weights  # noqa: E402
from engine.model import Model  # noqa: E402
from engine.sampler import Sampler, SamplingParams  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = (
    "An inference engine is the software that turns a trained neural network into "
    "generated text. It has two jobs that look nothing alike. The first is prefill: "
    "take the whole prompt, run it through the network once, and fill a cache with "
    "the intermediate attention state. The second is decode: produce one token at a "
    "time, reusing that cache. "
)


def build_prompt(tok: Tokenizer, n: int) -> list[int]:
    ids = tok.encode(SEED)
    while len(ids) < n:
        ids += ids
    return ids[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = ModelConfig.from_pretrained(args.model_dir)
    tok = Tokenizer(args.model_dir)
    prompt_ids = build_prompt(tok, args.prompt_tokens)

    t0 = time.perf_counter()
    weights = load_weights(args.model_dir, device=args.device, dtype=args.dtype)
    model = Model(weights)
    if args.device == "cuda":
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t0

    sampler = Sampler(
        SamplingParams(
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        ),
        device=args.device,
    )
    config = GenerationConfig(max_new_tokens=args.new_tokens, ignore_eos=True)

    # Warmup: CUDA context, cuBLAS autotune, allocator growth.
    generate(model, tok, prompt_ids, sampler, config)

    runs = []
    peaks = []
    for _ in range(args.runs):
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        runs.append(generate(model, tok, prompt_ids, sampler, config))
        if args.device == "cuda":
            peaks.append(torch.cuda.max_memory_allocated() / 1024**3)

    median = statistics.median
    prefill_s = median([r.prefill_s for r in runs])
    ttft_s = median([r.ttft_s for r in runs])
    itl_s = median([r.itl_s for r in runs])
    decode_tps = median([r.decode_tps for r in runs])
    peak = max(peaks) if peaks else 0.0
    sampling = "greedy" if args.temperature == 0.0 else (
        f"t={args.temperature} k={args.top_k} p={args.top_p}"
    )

    print("=" * 64)
    print(f"  ours (stage 5, generate): {cfg.model_id}  {args.dtype} on {args.device}")
    print("=" * 64)
    print(f"  load                 {load_s:8.2f} s")
    print(f"  prefill              {args.prompt_tokens / prefill_s:8.1f} tok/s "
          f"({prefill_s * 1000:.0f} ms for {args.prompt_tokens} tokens)")
    print(f"  TTFT                 {ttft_s * 1000:8.1f} ms")
    print(f"  decode               {decode_tps:8.1f} tok/s "
          f"({itl_s * 1000:.1f} ms/token, {sampling})")
    if args.device == "cuda":
        print(f"  peak VRAM            {peak:8.2f} GiB")

    hf_path = ROOT / "bench" / "results" / f"hf_baseline_{cfg.model_id}.json"
    if hf_path.exists():
        hf = json.loads(hf_path.read_text())["median"]
        print("\n  vs HuggingFace (from stage 0):")
        print(f"    prefill   {hf['prefill_tps']:8.1f} tok/s   "
              f"(ours {args.prompt_tokens / prefill_s:.1f})")
        print(f"    decode    {hf['decode_tps']:8.1f} tok/s   (ours {decode_tps:.1f})")

    out = ROOT / "bench" / "results" / f"ours_stage5_{cfg.model_id}.json"
    payload = {
        "model": cfg.model_id,
        "stage": 5,
        "implementation": "ours",
        "dtype": args.dtype,
        "prompt_tokens": args.prompt_tokens,
        "new_tokens": args.new_tokens,
        "sampling": sampling,
        "prefill_ms": prefill_s * 1000,
        "ttft_ms": ttft_s * 1000,
        "itl_ms": itl_s * 1000,
        "decode_tps": decode_tps,
        "prefill_tps": args.prompt_tokens / prefill_s,
        "peak_vram_gib": peak,
        "runs": args.runs,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n  saved -> {out}")


if __name__ == "__main__":
    main()
