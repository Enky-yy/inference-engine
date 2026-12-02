#!/usr/bin/env python3
"""Show how temperature / top-k / top-p reshape a real next-token distribution.

This is a stage-4 demo, not a generation loop: we run one forward pass and look
at the distribution for the next token. The generation loop arrives in stage 5.

    python scripts/sample_demo.py models/Qwen3-0.6B
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.loader import load_weights  # noqa: E402
from engine.model import Model  # noqa: E402
from engine.sampler import (  # noqa: E402
    Sampler,
    SamplingParams,
    top_k_filter,
    top_p_filter,
)
from engine.tokenizer import Tokenizer  # noqa: E402

PROMPT = "The capital of France is"


def show(tok: Tokenizer, title: str, scores: torch.Tensor, k: int = 8) -> None:
    """Print the top-k tokens of a (possibly filtered) distribution."""
    probs = torch.softmax(scores.to(torch.float32), dim=-1)
    kept = int(torch.isfinite(scores[0]).sum().item())
    k = min(k, kept)

    top = torch.topk(probs, k, dim=-1)
    print(f"\n{title}  ({kept} tokens kept)")
    for p, idx in zip(top.values[0].tolist(), top.indices[0].tolist()):
        print(f"  {p:6.3f}  {idx:6d}  {tok.decode([idx])!r}")


def main() -> None:
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "models/Qwen3-0.6B"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = Tokenizer(model_dir)
    weights = load_weights(model_dir, device=device, dtype="bfloat16")
    model = Model(weights)

    ids = torch.tensor([tok.encode(PROMPT)], device=device)
    with torch.inference_mode():
        logits = model(ids)[:, -1].float()  # [1, vocab], last position only

    print(f"\nprompt: {PROMPT!r}  ({ids.shape[1]} tokens)")

    show(tok, "raw softmax", logits)
    show(tok, "temperature 0.6", logits / 0.6)
    show(tok, "top-k 20 (on raw logits)", top_k_filter(logits, 20))
    show(tok, "top-p 0.95 (on raw logits)", top_p_filter(logits, 0.95))

    scaled = logits / 0.6
    show(
        tok,
        "Qwen3 defaults: t=0.6 -> top-k 20 -> top-p 0.95",
        top_p_filter(top_k_filter(scaled, 20), 0.95),
    )

    print("\ngreedy:", repr(tok.decode([logits.argmax(dim=-1).item()])))

    # Default sampling on a confident prompt is nearly deterministic.
    sampler = Sampler(SamplingParams(seed=0), device=device)
    draws = [sampler(logits).item() for _ in range(8)]
    print("eight draws at t=0.6:", [tok.decode([i]) for i in draws])

    # At t=1.0 the same prompt exposes its tail.
    flat = Sampler(
        SamplingParams(temperature=1.0, top_k=0, top_p=1.0, seed=0),
        device=device,
    )
    counts = Counter(flat(logits).item() for _ in range(32))
    print(
        "32 draws at t=1.0:",
        [(tok.decode([i]), n) for i, n in counts.most_common(6)],
    )


if __name__ == "__main__":
    main()
