#!/usr/bin/env python3
"""Compare our forward pass against HuggingFace, interactively.

    python scripts/compare_logits.py models/Qwen3-0.6B
    python scripts/compare_logits.py models/Qwen3-0.6B --layers
    python scripts/compare_logits.py models/Qwen3-0.6B --text "Hello" --dtype bfloat16

Prints the logit difference, the top-5 next tokens from each implementation,
and with --layers, the residual-stream difference at every layer -- which is
how you find *where* a bug is instead of just knowing one exists.

Memory note: HF and our model are loaded one after the other and freed, because
two fp32 copies of a 0.6 B model do not fit in 6 GB alongside activations.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.config import ModelConfig  # noqa: E402
from engine.loader import load_weights  # noqa: E402
from engine.model import Model  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

DEFAULT_TEXT = "The capital of France is"


def free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def hf_pass(model_dir: Path, ids: torch.Tensor, dtype: torch.dtype, device: str, want_layers: bool):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    ).to(device).eval()

    captured: dict[str, torch.Tensor] = {}
    if want_layers:
        def make_hook(name: str):
            def hook(_module, _inputs, output):
                tensor = output[0] if isinstance(output, (tuple, list)) else output
                captured[name] = tensor.detach().float().cpu()

            return hook

        model.model.embed_tokens.register_forward_hook(make_hook("embed"))
        for i, layer in enumerate(model.model.layers):
            layer.register_forward_hook(make_hook(f"layer{i}"))
        model.model.norm.register_forward_hook(make_hook("final"))

    with torch.inference_mode():
        logits = model(ids.to(device)).logits
    out = logits.float().cpu()

    ordered = []
    if want_layers:
        ordered.append(captured["embed"])
        ordered.extend(captured[f"layer{i}"] for i in range(len(model.model.layers)))
        ordered.append(captured["final"])

    del model, logits
    free()
    return out, ordered


def our_pass(model_dir: Path, ids: torch.Tensor, dtype: str, device: str, want_layers: bool):
    weights = load_weights(model_dir, device=device, dtype=dtype)
    model = Model(weights)

    hidden: list[torch.Tensor] | None = [] if want_layers else None
    with torch.inference_mode():
        logits = model(ids.to(device), hidden_states_out=hidden)
    out = logits.float().cpu()
    hidden_cpu = [h.detach().float().cpu() for h in hidden] if hidden is not None else []

    del model, weights, logits
    free()
    return out, hidden_cpu


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--layers", action="store_true", help="compare per-layer residual streams")
    ap.add_argument("--tolerance", type=float, default=1e-4)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    cfg = ModelConfig.from_pretrained(model_dir)
    dtype = getattr(torch, args.dtype)

    tok = Tokenizer(model_dir)
    ids = torch.tensor([tok.encode(args.text)])
    print(f"model   {cfg.model_id} ({args.dtype}, {args.device})")
    print(f"prompt  {ids.shape[1]} tokens: {args.text!r}\n")

    ref, ref_layers = hf_pass(model_dir, ids, dtype, args.device, args.layers)
    ours, our_layers = our_pass(model_dir, ids, args.dtype, args.device, args.layers)

    diff = (ours - ref).abs()
    max_diff = diff.max().item()
    print("logits")
    print(f"  max |ours - hf|   {max_diff:.3e}")
    print(f"  mean |ours - hf|  {diff.mean().item():.3e}")
    print(f"  argmax agreement  {torch.equal(ours.argmax(-1), ref.argmax(-1))}")

    last_o, last_r = ours[0, -1], ref[0, -1]
    top_o = torch.topk(last_o, 5)
    top_r = torch.topk(last_r, 5)
    print("\n  next-token top-5")
    print(f"  {'ours':>24s}   {'hf':>24s}")
    for (ov, oi), (rv, ri) in zip(zip(top_o.values, top_o.indices), zip(top_r.values, top_r.indices)):
        print(f"  {tok.decode([oi.item()])!r:>18s} {ov.item():8.3f}   "
              f"{tok.decode([ri.item()])!r:>18s} {rv.item():8.3f}")

    if args.layers and ref_layers:
        print("\n  per-layer residual max diff (layer 0..N, then final norm)")
        for i, (h_ours, h_ref) in enumerate(zip(our_layers, ref_layers)):
            d = (h_ours - h_ref).abs().max().item()
            label = "embed" if i == 0 else ("final" if i == len(our_layers) - 1 else f"layer {i - 1}")
            print(f"    {label:>10s}  {d:.3e}")

    ok = max_diff < args.tolerance
    print(f"\n  {'PASS' if ok else 'FAIL'} (tolerance {args.tolerance:g})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
