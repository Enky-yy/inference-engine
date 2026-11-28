#!/usr/bin/env python3
"""Stage 1: look inside a checkpoint.

Prints the architecture, the real tensor shapes, and -- most importantly -- the
arithmetic that will drive every optimization later:

    decode speed ceiling  =  memory bandwidth  /  bytes of weights

Usage:
    python scripts/inspect_model.py models/Qwen3-0.6B
    python scripts/inspect_model.py models/Qwen3-0.6B --bandwidth 192
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.config import ModelConfig  # noqa: E402
from engine.loader import load_weights  # noqa: E402


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TiB"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--dtype", default=None, help="bf16 (default), fp16, fp32")
    ap.add_argument(
        "--bandwidth",
        type=float,
        default=192.0,
        help="effective memory bandwidth in GB/s (RTX 3050 Laptop ~192)",
    )
    ap.add_argument("--no-load", action="store_true", help="config only, skip tensors")
    args = ap.parse_args()

    cfg = ModelConfig.from_pretrained(args.model_dir)

    print("=" * 74)
    print(f"  {cfg.model_id}")
    print("=" * 74)
    rows = [
        ("layers", cfg.num_hidden_layers),
        ("hidden_size", cfg.hidden_size),
        ("attention heads (q)", cfg.num_attention_heads),
        ("attention heads (kv)", cfg.num_key_value_heads),
        ("  -> query heads per KV head", cfg.num_key_value_groups),
        ("head_dim", cfg.head_dim),
        ("q_proj / kv_proj out dim", f"{cfg.q_proj_dim} / {cfg.kv_proj_dim}"),
        ("intermediate_size", cfg.intermediate_size),
        ("vocab_size", cfg.vocab_size),
        ("max_position_embeddings", cfg.max_position_embeddings),
        ("rope_theta", f"{cfg.rope_theta:g}"),
        ("rms_norm_eps", f"{cfg.rms_norm_eps:g}"),
        ("tie_word_embeddings", cfg.tie_word_embeddings),
        ("qk_norm", cfg.has_qk_norm),
        ("checkpoint dtype", cfg.dtype),
    ]
    for k, v in rows:
        print(f"  {k:32s} {v}")

    if args.no_load:
        return

    w = load_weights(args.model_dir, device="cpu", dtype=args.dtype or "bfloat16")

    print("\n" + "-" * 74)
    print("  tensor shapes (first layer, then per-layer totals)")
    print("-" * 74)
    for name, shape, dtype, nbytes in w.summary()[:11]:
        print(f"  {name:28s} {str(shape):24s} {dtype:9s} {human(nbytes):>10s}")

    print("\n" + "-" * 74)
    print("  accounting")
    print("-" * 74)
    actual = sum(nb for _, _, _, nb in w.summary())
    analytic = cfg.param_count() * w.embed.element_size()
    print(f"  {'params (analytic)':32s} {cfg.param_count()/1e6:>10.1f} M")
    print(f"  {'tensors (loaded)':32s} {w.nbytes/1e6:>10.1f} MB")
    print(f"  {'  analytic estimate':32s} {analytic/1e6:>10.1f} MB")
    print(f"  {'checkpoint on disk':32s} {w.disk_bytes/1e6:>10.1f} MB")
    print(f"  {'tied embeddings':32s} {w.tied_embeddings}")
    if w.disk_bytes > w.nbytes:
        print(
            f"  {'  reclaimed on load':32s} "
            f"{(w.disk_bytes - w.nbytes)/1e6:>10.1f} MB"
        )
    for note in w.notes:
        print(f"  note: {note}")
    if w.skipped:
        print(f"  skipped {len(w.skipped)} keys, e.g. {w.skipped[:3]}")

    # ---- the numbers that matter ------------------------------------------
    weight_gib = w.nbytes / 1024**3
    kv_tok = cfg.kv_bytes_per_token()
    bw = args.bandwidth * 1e9

    print("\n" + "-" * 74)
    print("  why decode is slow (the roofline)")
    print("-" * 74)
    print(f"  weights                       {weight_gib:>8.3f} GiB")
    print(f"  bytes streamed per token      {w.nbytes/1e6:>8.1f} MB")
    print(f"  bandwidth assumed             {args.bandwidth:>8.1f} GB/s")
    print(
        f"  -> decode ceiling             {bw / w.nbytes:>8.1f} tok/s   "
        f"(all weights read once per token)"
    )
    print()
    print(f"  KV cache per token            {human(kv_tok):>10s}")
    for ctx in (2048, 4096, 8192):
        print(f"    context {ctx:>5d}             {human(kv_tok * ctx):>10s}")
    print()
    print("  Note: with batch B the weights are read once for B tokens, so")
    print("  throughput scales with B until compute or KV memory becomes the")
    print("  limit. That is the whole argument for batching (stage 6).")


if __name__ == "__main__":
    main()
