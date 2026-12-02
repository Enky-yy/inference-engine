"""Stage 4 gates: sampling must match HF, preserve its invariants, and be seedable.

Three tiers:

  1. Per-filter parity with HuggingFace's own logits processors/warpers.  These
     pin the exact semantics (including the top-p boundary and top-k ties).
  2. Distribution properties: top-k/top-p support, temperature monotonicity,
     repetition-penalty direction, empirical frequency vs softmax.
  3. A real-model smoke test: greedy sampling matches argmax, and seeded
     sampling is reproducible.

Everything except the last section runs without a model download.
"""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch
from transformers.generation.logits_process import (
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from engine.sampler import (
    Sampler,
    SamplingParams,
    apply_repetition_penalty,
    apply_temperature,
    top_k_filter,
    top_p_filter,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(0)


# ------------------------------------------------------------ HF parity


def test_repetition_penalty_matches_hf():
    B, V, H = 3, 64, 11
    logits = torch.randn(B, V)
    history = torch.randint(0, V, (B, H))

    ref = RepetitionPenaltyLogitsProcessor(1.3)(history, logits.clone())
    ours = apply_repetition_penalty(logits, history, 1.3)

    assert torch.allclose(ours, ref, atol=0, rtol=0), (ours - ref).abs().max()


def test_repetition_penalty_is_a_noop_at_1():
    logits = torch.randn(2, 8)
    history = torch.randint(0, 8, (2, 4))

    assert torch.equal(apply_repetition_penalty(logits, history, 1.0), logits)


def test_repetition_penalty_handles_duplicate_history_ids():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    duplicated = torch.tensor([[0, 0, 0, 1, 1]])
    unique = torch.tensor([[0, 1]])

    a = apply_repetition_penalty(logits, duplicated, 1.5)
    b = apply_repetition_penalty(logits, unique, 1.5)
    assert torch.equal(a, b)


def test_repetition_penalty_broadcasts_one_dimensional_history():
    logits = torch.tensor([[2.0, 1.0, 0.0], [2.0, 1.0, 0.0]])
    history = torch.tensor([0])

    got = apply_repetition_penalty(logits, history, 2.0)
    want = apply_repetition_penalty(logits, torch.tensor([[0], [0]]), 2.0)
    assert torch.equal(got, want)


def test_repetition_penalty_rejects_out_of_vocab_ids():
    logits = torch.randn(1, 8)
    with pytest.raises(ValueError, match="vocabulary"):
        apply_repetition_penalty(logits, torch.tensor([[8]]), 1.2)
    with pytest.raises(ValueError, match="vocabulary"):
        apply_repetition_penalty(logits, torch.tensor([[-1]]), 1.2)


def test_temperature_matches_hf():
    logits = torch.randn(2, 16)
    ref = TemperatureLogitsWarper(0.7)(None, logits.clone())
    ours = apply_temperature(logits, 0.7)

    assert torch.equal(ours, ref)


@pytest.mark.parametrize("k", [1, 2, 7, 16, 64])
def test_top_k_matches_hf(k):
    logits = torch.randn(2, 16)
    ref = TopKLogitsWarper(k)(None, logits.clone())
    ours = top_k_filter(logits, k)

    assert torch.equal(ours, ref)


def test_top_k_ties_match_hf():
    """HF keeps every token tied with the k-th value, not exactly k tokens."""
    logits = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    ref = TopKLogitsWarper(2)(None, logits.clone())
    ours = top_k_filter(logits, 2)

    assert torch.equal(ours, ref)
    assert torch.isfinite(ours).sum().item() == 3


@pytest.mark.parametrize("p", [0.1, 0.5, 0.9, 0.95, 0.999, 1.0])
def test_top_p_matches_hf(p):
    logits = torch.randn(2, 16)
    ref = TopPLogitsWarper(p)(None, logits.clone())
    ours = top_p_filter(logits, p)

    assert torch.equal(ours, ref)


def test_filters_do_not_mutate_the_input():
    logits = torch.randn(2, 16)
    before = logits.clone()

    top_k_filter(logits, 3)
    top_p_filter(logits, 0.9)
    apply_repetition_penalty(logits, torch.randint(0, 16, (2, 4)), 1.2)

    assert torch.equal(logits, before)


# ------------------------------------------------------------ properties


def _draws(
    sampler: Sampler,
    logits: torch.Tensor,
    n: int,
    history: torch.Tensor | None = None,
) -> torch.Tensor:
    """n calls -> [n, B, 1]."""
    return torch.stack([sampler(logits, history) for _ in range(n)], dim=0)


def test_temperature_zero_is_greedy():
    logits = torch.tensor([[1.0, 5.0, 3.0, 2.0]])
    sampler = Sampler(SamplingParams(temperature=0.0), device="cpu")

    assert sampler(logits).item() == 1


def test_top_k_one_is_greedy():
    logits = torch.randn(1, 64)
    sampler = Sampler(
        SamplingParams(temperature=1.0, top_k=1, top_p=1.0, seed=0),
        device="cpu",
    )

    want = logits.argmax(dim=-1, keepdim=True)
    assert torch.all(_draws(sampler, logits, 50) == want)


def test_greedy_still_applies_repetition_penalty():
    """Processors run before the greedy decision, as they do in HF."""
    logits = torch.tensor([[2.0, 1.9]])
    history = torch.tensor([[0]])  # 2.0 / 2.0 = 1.0 < 1.9
    sampler = Sampler(
        SamplingParams(temperature=0.0, repetition_penalty=2.0),
        device="cpu",
    )

    assert sampler(logits, history).item() == 1


def test_top_k_never_returns_a_token_outside_the_support():
    logits = torch.tensor([[5.0, 4.0, 3.0, 0.0, -5.0]])
    sampler = Sampler(
        SamplingParams(temperature=1.0, top_k=3, top_p=1.0, seed=0),
        device="cpu",
    )

    assert set(_draws(sampler, logits, 1_000).flatten().tolist()) <= {0, 1, 2}


def test_top_p_never_returns_a_token_outside_the_nucleus():
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0]])
    kept = torch.isfinite(top_p_filter(logits, 0.8))[0]
    sampler = Sampler(
        SamplingParams(temperature=1.0, top_k=0, top_p=0.8, seed=0),
        device="cpu",
    )

    ids = _draws(sampler, logits, 1_000).flatten()
    assert kept[ids].all()


def test_empirical_distribution_matches_softmax():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    want = torch.softmax(logits, dim=-1)[0]

    sampler = Sampler(
        SamplingParams(temperature=1.0, top_k=0, top_p=1.0, seed=1234),
        device="cpu",
    )
    draws = _draws(sampler, logits, 4_000).flatten()
    freq = torch.bincount(draws, minlength=4).float() / len(draws)

    assert (freq - want).abs().max() < 0.03, (freq, want)


def test_pipeline_matches_hf_composition():
    """The whole chain -- penalty -> temp -> top-k -> top-p -- matches HF."""
    logits = torch.randn(1, 16)
    history = torch.tensor([[1, 3, 5, 7, 1, 3]])
    params = SamplingParams(
        temperature=0.8,
        top_k=6,
        top_p=0.85,
        repetition_penalty=1.2,
        seed=0,
    )

    ref = logits.clone()
    ref = RepetitionPenaltyLogitsProcessor(params.repetition_penalty)(history, ref)
    ref = TemperatureLogitsWarper(params.temperature)(None, ref)
    ref = TopKLogitsWarper(params.top_k)(None, ref)
    ref = TopPLogitsWarper(params.top_p)(None, ref)
    want = torch.softmax(ref, dim=-1)[0]

    sampler = Sampler(params, device="cpu")
    draws = _draws(sampler, logits, 8_000, history).flatten()

    support = torch.isfinite(ref)[0]
    assert support[draws].all(), "sampled from outside the filtered support"

    freq = torch.bincount(draws, minlength=16).float() / len(draws)
    assert (freq - want).abs().max() < 0.03, (freq, want)


def test_same_seed_reproduces_the_same_draws():
    logits = torch.randn(1, 32)
    params = SamplingParams(seed=7)

    a = _draws(Sampler(params, device="cpu"), logits, 20)
    b = _draws(Sampler(params, device="cpu"), logits, 20)

    assert torch.equal(a, b)


def test_batch_rows_use_their_own_distributions():
    logits = torch.full((2, 8), -100.0)
    logits[0, :2] = 0.0   # row 0 support: {0, 1}
    logits[1, 6:] = 0.0   # row 1 support: {6, 7}

    sampler = Sampler(
        SamplingParams(temperature=1.0, top_k=0, top_p=1.0, seed=0),
        device="cpu",
    )
    ids = _draws(sampler, logits, 200)

    assert set(ids[:, 0, 0].tolist()) <= {0, 1}
    assert set(ids[:, 1, 0].tolist()) <= {6, 7}


def test_repetition_penalty_moves_positive_and_negative_logits_down():
    logits = torch.tensor([[3.0, -2.0, 0.0]])
    history = torch.tensor([[0, 1]])

    before = torch.softmax(logits, dim=-1)
    after = torch.softmax(apply_repetition_penalty(logits, history, 2.0), dim=-1)

    assert after[0, 0] < before[0, 0]   # positive: divided
    assert after[0, 1] < before[0, 1]   # negative: multiplied -> more negative


def test_invalid_params_raise():
    with pytest.raises(ValueError):
        SamplingParams(temperature=-0.1)
    with pytest.raises(ValueError):
        SamplingParams(top_k=-1)
    with pytest.raises(ValueError):
        SamplingParams(top_p=0.0)
    with pytest.raises(ValueError):
        SamplingParams(top_p=1.1)
    with pytest.raises(ValueError):
        SamplingParams(repetition_penalty=0.9)


def test_wrong_logits_shape_raises():
    sampler = Sampler(SamplingParams(), device="cpu")

    with pytest.raises(ValueError, match=r"\[B, V\]"):
        sampler(torch.randn(2, 3, 4))


# ------------------------------------------------- real-model smoke tests


@pytest.fixture(scope="module")
def real_logits():
    if not (MODEL_DIR / "config.json").exists():
        pytest.skip("run scripts/download_model.py first")
    if not (MODEL_DIR / "tokenizer.json").exists():
        pytest.skip("tokenizer missing")

    from engine.loader import load_weights
    from engine.model import Model
    from engine.tokenizer import Tokenizer

    tok = Tokenizer(MODEL_DIR)
    weights = load_weights(MODEL_DIR, device=DEVICE, dtype="bfloat16")
    model = Model(weights)
    ids = torch.tensor([tok.encode("The capital of France is")], device=DEVICE)

    with torch.inference_mode():
        logits = model(ids)[:, -1]

    yield logits

    del model, weights
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_greedy_sampler_matches_argmax_on_real_logits(real_logits):
    sampler = Sampler(SamplingParams(temperature=0.0), device=real_logits.device)

    got = sampler(real_logits)
    want = real_logits.float().argmax(dim=-1, keepdim=True)

    assert torch.equal(got, want)
    assert got.shape == (1, 1)


def test_seeded_sampling_from_real_logits_is_reproducible(real_logits):
    params = SamplingParams(
        temperature=0.6, top_k=20, top_p=0.95, seed=42
    )

    a = Sampler(params, device=real_logits.device)(real_logits)
    b = Sampler(params, device=real_logits.device)(real_logits)

    assert torch.equal(a, b)
    assert 0 <= a.item() < real_logits.shape[-1]
