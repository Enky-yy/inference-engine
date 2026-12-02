#!/usr/bin/env python3
"""Stage 5: generate text with our engine.

    python scripts/generate.py models/Qwen3-0.6B "The capital of France is"
    python scripts/generate.py models/Qwen3-0.6B "Once upon a time" \
        --max-new-tokens 64 --seed 0
    echo "def fib(n):" | python scripts/generate.py models/Qwen3-0.6B -
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.generate import GenerationConfig, generate  # noqa: E402
from engine.loader import load_weights  # noqa: E402
from engine.model import Model  # noqa: E402
from engine.sampler import Sampler, SamplingParams  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 5 generation CLI")
    ap.add_argument("model_dir")
    ap.add_argument("prompt", help="prompt text, or - to read stdin")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--greedy", action="store_true", help="same as --temperature 0")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--echo-prompt", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
    if not prompt:
        raise SystemExit("empty prompt")

    tok = Tokenizer(args.model_dir)
    weights = load_weights(args.model_dir, device=args.device, dtype=args.dtype)
    model = Model(weights)

    params = SamplingParams(
        temperature=0.0 if args.greedy else args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    sampler = Sampler(params, device=args.device)
    prompt_ids = tok.encode(prompt)

    def emit(chunk: str) -> None:
        sys.stdout.write(chunk)
        sys.stdout.flush()

    if args.echo_prompt and not args.no_stream:
        emit(prompt)

    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=prompt_ids,
        sampler=sampler,
        config=GenerationConfig(max_new_tokens=args.max_new_tokens),
        on_token=None if args.no_stream else emit,
    )

    if args.no_stream:
        sys.stdout.write((prompt if args.echo_prompt else "") + result.text + "\n")
    else:
        sys.stdout.write("\n")
    sys.stdout.flush()

    if result.decode_s > 0 and result.decode_steps > 0:
        throughput = f"{result.decode_tps:.1f} tok/s"
    else:
        throughput = "n/a"

    print(
        f"prefill {result.prompt_tokens} tok in {result.prefill_s * 1000:.0f} ms | "
        f"{result.new_tokens} tok in {result.decode_s:.2f} s, {throughput} | "
        f"stop={result.stop_reason}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
