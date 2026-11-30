"""Stage 2 gate: our forward pass must reproduce HuggingFace logits.

Run sequentially on purpose -- HF and our model are each ~2.4 GB in fp32, and
loading both at once would OOM a 6 GB card.  Compute HF's logits, free the
model, then compute ours and compare.

Tolerance: 1e-4 absolute on logits, in fp32.  bf16 is checked separately with a
looser bound, because bf16 accumulation error is ~1e-2 by nature.
"""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch

from engine.config import ModelConfig
from engine.loader import load_weights
from engine.model import Model
from engine.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "Qwen3-0.6B"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "config.json").exists(),
    reason="run scripts/download_model.py first",
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "In a distant galaxy, an inference engine must decide between prefill and "
    "decode. Prefill processes the whole prompt at once, while decode produces "
    "one token at a time. The KV cache",
]


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _hf_logits(input_ids: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=dtype, attn_implementation="eager"
    )
    model.to(DEVICE).eval()
    with torch.inference_mode():
        logits = model(input_ids.to(DEVICE)).logits
    out = logits.float().cpu()
    del model, logits
    _free()
    return out


def _our_logits(input_ids: torch.Tensor) -> torch.Tensor:
    weights = load_weights(MODEL_DIR, device=DEVICE, dtype="float32")
    model = Model(weights)
    with torch.inference_mode():
        logits = model(input_ids.to(DEVICE))
    out = logits.float().cpu()
    del model, weights, logits
    _free()
    return out


@pytest.fixture(scope="module")
def enc():
    if not (MODEL_DIR / "tokenizer.json").exists():
        pytest.skip("tokenizer missing")
    tok = Tokenizer(MODEL_DIR)
    ids = [tok.encode(p) for p in PROMPTS]
    return [torch.tensor([i]) for i in ids]


def test_config_matches_script(enc):
    cfg = ModelConfig.from_pretrained(MODEL_DIR)
    assert cfg.head_dim == 128 and cfg.has_qk_norm
    assert cfg.rope_theta == 1_000_000.0
    assert cfg.tie_word_embeddings


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_logits_match_hf_fp32(enc, idx):
    ids = enc[idx]
    ref = _hf_logits(ids)
    ours = _our_logits(ids)

    assert ours.shape == ref.shape == (1, ids.shape[1], ModelConfig.from_pretrained(MODEL_DIR).vocab_size)

    diff = (ours - ref).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    # argmax agreement matters even more than the raw number
    assert torch.equal(ours.argmax(-1), ref.argmax(-1)), "top-1 token differs"

    assert max_diff < 1e-4, (
        f"prompt {idx}: max|ours-hf| = {max_diff:.3e}, mean = {mean_diff:.3e}"
    )


def test_bf16_logits_are_close(enc):
    """bf16 is what we actually ship; 1e-2 is the honest bound."""
    ids = enc[0]
    ref = _hf_logits(ids, dtype=torch.bfloat16)  # like with like

    weights = load_weights(MODEL_DIR, device=DEVICE, dtype="bfloat16")
    model = Model(weights)
    with torch.inference_mode():
        ours = model(ids.to(DEVICE)).float().cpu()
    del model, weights
    _free()

    max_diff = (ours - ref).abs().max().item()
    assert max_diff < 2e-2, f"bf16 max diff {max_diff:.3e}"
    assert torch.equal(ours.argmax(-1), ref.argmax(-1))
