"""Stage 6 gate, part 1: batching must not change any row's answer.

The reference is always the stage-3 single-sequence path: prefill the same
prompt into a `KVCache` of batch 1 and compare logits.  If a batched forward
lets rows attend across the batch, or uses the wrong position offset, these
tests fail before any scheduler exists.
"""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch

from engine.cache import BatchKVCache, KVCache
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


@pytest.fixture(scope="module")
def model():
    weights = load_weights(MODEL_DIR, device=DEVICE, dtype="float32")
    m = Model(weights)
    yield m

    del m, weights
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def ids():
    """A 64-token prompt: long enough to make a position bug visible."""
    tok = Tokenizer(MODEL_DIR)
    base = tok.encode("The capital of France is")
    assert base, "tokenizer returned an empty prompt"
    return torch.tensor([(base * 32)[:64]], device=DEVICE)


def batch_cache(model: Model, n: int, capacity: int) -> BatchKVCache:
    c = BatchKVCache(
        model.config,
        max_batch_size=n,
        max_seq_len=capacity,
        device=DEVICE,
        dtype=torch.float32,
    )
    for _ in range(n):
        c.add_slot()
    return c


def single_cache(model: Model, capacity: int) -> KVCache:
    return KVCache(
        model.config,
        batch_size=1,
        max_seq_len=capacity,
        device=DEVICE,
        dtype=torch.float32,
    )


# ------------------------------------------------------------ logit parity


def test_batched_prefill_matches_individual_prefill(model, ids):
    a = ids
    b = torch.roll(ids, shifts=-1, dims=1)  # same length, different content
    cache = batch_cache(model, 2, 64 + 8)

    with torch.inference_mode():
        cache.set_rows([0, 1])
        got = model(torch.cat([a, b], dim=0), cache=cache, logits_to_keep=1)[:, 0]

        ref_a = model(a, cache=single_cache(model, 72), logits_to_keep=1)[:, 0]
        ref_b = model(b, cache=single_cache(model, 72), logits_to_keep=1)[:, 0]

    assert got.shape == (2, model.config.vocab_size)
    assert torch.allclose(got[0], ref_a[0], atol=1e-4), (
        (got[0] - ref_a[0]).abs().max().item()
    )
    assert torch.allclose(got[1], ref_b[0], atol=1e-4), (
        (got[1] - ref_b[0]).abs().max().item()
    )
    assert torch.equal(
        got.argmax(-1), torch.stack([ref_a[0].argmax(), ref_b[0].argmax()])
    )


def test_batched_decode_uses_per_row_positions(model, ids):
    a = ids
    b = torch.roll(ids, shifts=-1, dims=1)
    cache = batch_cache(model, 2, 64 + 8)
    sa, sb = single_cache(model, 72), single_cache(model, 72)

    with torch.inference_mode():
        # Prefill each row at a different time, as the scheduler will.
        cache.set_rows([0])
        model(a[:, :-1], cache=cache)
        cache.set_rows([1])
        model(b[:, :-1], cache=cache)

        cache.set_rows([0, 1])
        got = model(
            torch.cat([a[:, -1:], b[:, -1:]], dim=0),
            cache=cache,
            logits_to_keep=1,
        )[:, 0]

        model(a[:, :-1], cache=sa)
        ref_a = model(a[:, -1:], cache=sa)[:, -1]
        model(b[:, :-1], cache=sb)
        ref_b = model(b[:, -1:], cache=sb)[:, -1]

    assert torch.allclose(got[0], ref_a[0], atol=1e-4)
    assert torch.allclose(got[1], ref_b[0], atol=1e-4)
    assert torch.equal(
        got.argmax(-1),
        torch.stack([ref_a[0].argmax(), ref_b[0].argmax()]),
    )


def test_poisoned_slot_never_affects_another_row(model, ids):
    """An unselected slot full of garbage must not enter the attention window."""
    prompt = ids[:, :32]
    cache = batch_cache(model, 2, 64)

    for i in range(len(cache.k)):
        cache.k[i][0].normal_()
        cache.v[i][0].normal_()
    cache.lengths[0] = 40

    with torch.inference_mode():
        cache.set_rows([1])
        got = model(prompt, cache=cache, logits_to_keep=1)[:, 0]
        ref = model(prompt, cache=single_cache(model, 64), logits_to_keep=1)[:, 0]

    assert torch.allclose(got[0], ref[0], atol=1e-4), (
        (got[0] - ref[0]).abs().max().item()
    )


def test_logits_to_keep_matches_the_last_position(model, ids):
    prompt = ids[:, :16]
    with torch.inference_mode():
        full = model(prompt)
        last = model(prompt, logits_to_keep=1)

    assert last.shape == (1, 1, model.config.vocab_size)
    assert torch.allclose(last[:, 0], full[:, -1], atol=1e-4)


# ------------------------------------------------------------------ errors


def test_batch_size_reflects_selected_rows_not_slots(model, ids):
    c = batch_cache(model, 3, 64)
    c.set_rows([2])

    assert c.num_slots == 3
    assert c.batch_size == 1

    with torch.inference_mode():
        model(ids[:, :8], cache=c)


def test_batch_size_mismatch_is_loud(model, ids):
    c = batch_cache(model, 2, 64)
    c.set_rows([0])

    with pytest.raises(ValueError, match="batch"):
        model(torch.cat([ids, ids], dim=0), cache=c)


def test_logits_to_keep_is_validated(model, ids):
    with pytest.raises(ValueError, match="logits_to_keep"):
        model(ids[:, :8], logits_to_keep=0)
