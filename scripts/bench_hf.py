#!/usr/bin/env python3
"""Stage 0: the baseline scoreboard.

Run HuggingFace's own implementation and record the four numbers every later
stage is judged against:

    TTFT          time to first token  (prefill cost, latency)
    prefill t/s   prompt tokens / prefill seconds  (compute-bound)
    decode t/s    tokens / decode seconds          (bandwidth-bound)
    peak VRAM     how much of the 6 GiB we actually use

Usage:
    python scripts/bench_hf.py models/Qwen3-0.6B
    python scripts/bench_hf.py models/Qwen3-0.6B --prompt-tokens 1024 --new-tokens 256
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

PROMPT_SEED = (
    "An inference engine is the software that turns a trained neural network "
    "into generated text. It has two jobs that look nothing alike. The first "
    "is prefill: take the whole prompt, run it through the network once, and "
    "fill a cache with the intermediate attention state. The second is decode: "
    "produce one token at a time, reusing that cache, until the model emits an "
    "end-of-sequence token or we hit a limit. "
)


def build_prompt(tokenizer, n_tokens: int) -> list[int]:
    ids = tokenizer.encode(PROMPT_SEED, add_special_tokens=False)
    while len(ids) < n_tokens:
        ids += ids
    return ids[:n_tokens]


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--attn", default="sdpa", help="sdpa | eager | flash_attention_2")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)

    print(f"loading {args.model_dir} as {args.dtype} on {device} ...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, dtype=dtype, attn_implementation=args.attn
        )
    except TypeError:  # older transformers spelling
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, torch_dtype=dtype, attn_implementation=args.attn
        )
    model.to(device).eval()
    load_s = time.perf_counter() - t0
    sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    cfg = ModelConfig.from_pretrained(args.model_dir)
    prompt_ids = build_prompt(tok, args.prompt_tokens)
    input_ids = torch.tensor([prompt_ids], device=device)

    runs = []
    # warmup: the first run pays for CUDA context, cuBLAS autotuning, etc.
    for run in range(args.runs + 1):
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # inference_mode, not just no_grad: no autograd graph, no version
        # counters.  Forgetting this is the #1 cause of "my 1 GB model OOMs".
        with torch.inference_mode():
            t_start = time.perf_counter()
            out = model(input_ids, use_cache=True)
            past = out.past_key_values
            next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            sync(device)
            ttft = time.perf_counter() - t_start

            t_decode = time.perf_counter()
            for _ in range(args.new_tokens - 1):
                out = model(next_id, past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            sync(device)
            decode_s = time.perf_counter() - t_decode

        peak = (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else 0.0
        )
        if run == 0:
            continue  # discard warmup
        runs.append(
            {
                "ttft_s": ttft,
                "prefill_tps": len(prompt_ids) / ttft,
                "decode_tps": (args.new_tokens - 1) / decode_s,
                "peak_vram_gib": peak,
            }
        )

    med = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
    best = {k: (min if k.endswith("_s") else max)(r[k] for r in runs) for k in runs[0]}

    result = {
        "model": cfg.model_id,
        "implementation": "huggingface",
        "device": str(device),
        "dtype": args.dtype,
        "attn": args.attn,
        "prompt_tokens": len(prompt_ids),
        "new_tokens": args.new_tokens,
        "load_s": load_s,
        "median": med,
        "best": best,
        "runs": runs,
    }

    print("\n" + "=" * 62)
    print(f"  HF baseline: {cfg.model_id}  ({args.dtype}, {args.attn})")
    print("=" * 62)
    print(f"  load                     {load_s:8.2f} s")
    print(f"  TTFT                     {med['ttft_s']*1000:8.1f} ms   (best {best['ttft_s']*1000:.1f})")
    print(f"  prefill                  {med['prefill_tps']:8.1f} tok/s (best {best['prefill_tps']:.1f})")
    print(f"  decode                   {med['decode_tps']:8.1f} tok/s (best {best['decode_tps']:.1f})")
    if device.type == "cuda":
        print(f"  peak VRAM                {med['peak_vram_gib']:8.2f} GiB")

    wbytes = cfg.param_count() * torch.tensor([], dtype=dtype).element_size()
    print(
        f"\n  roofline check: {wbytes/1e9:.2f} GB of weights per token; "
        f"at 192 GB/s the ceiling is {192e9/wbytes:.0f} tok/s"
    )
    print(f"  we are at {100*med['decode_tps']/(192e9/wbytes):.0f}% of that ceiling\n")

    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parent.parent
        / "bench"
        / "results"
        / f"hf_baseline_{cfg.model_id}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
