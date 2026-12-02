"""Stage 5 gate: the loop, not the prose.

A scripted sampler decouples "what the model prefers" from "what the loop does",
so every append / stop / stream rule is testable deterministically.  The model
still runs, so the KV-cache path is exercised for real.

What is *not* tested here: the exact prose the model generates.  That is model
quality, not engine correctness, and it changes with seeds and hardware.
"""

from __future__ import annotations

import gc
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from engine.cache import KVCache
from engine.generate import GenerationConfig, generate
from engine.loader import load_weights
from engine.model import Model
from engine.sampler import Sampler, SamplingParams
from engine.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROMPT = "Hello"

# Valid Qwen3 vocabulary ids that are not special tokens.  Their decoded text is
# irrelevant; the loop only needs ids it can feed back.
SCRIPT = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "config.json").exists(),
    reason="run scripts/download_model.py first",
)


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
def tok():
    if not (MODEL_DIR / "tokenizer.json").exists():
        pytest.skip("tokenizer missing")
    return Tokenizer(MODEL_DIR)


def make_cache(model: Model, capacity: int, dtype=torch.float32) -> KVCache:
    return KVCache(
        model.config,
        batch_size=1,
        max_seq_len=capacity,
        device=DEVICE,
        dtype=dtype,
    )


class ScriptedSampler:
    """Return a fixed id sequence and record every history it receives."""

    def __init__(self, ids: list[int]):
        self._ids = iter(ids)
        self.histories: list[list[list[int]] | None] = []

    def __call__(self, logits: torch.Tensor, history: torch.Tensor | None = None):
        self.histories.append(None if history is None else history.tolist())
        return torch.tensor([[next(self._ids)]], device=logits.device)


# ------------------------------------------------------- greedy equivalence


def test_greedy_generate_matches_hand_rolled_loop(model, tok):
    """The real gate: the loop must agree with an independent cache loop."""
    n = 8
    prompt_ids = tok.encode(PROMPT)

    # Independent reference: prefill once, then feed each argmax back.
    cache = make_cache(model, len(prompt_ids) + n)
    want = []
    with torch.inference_mode():
        logits = model(torch.tensor([prompt_ids], device=DEVICE), cache=cache)
        for step in range(n):
            nxt = logits[:, -1].argmax(dim=-1)
            want.append(nxt.item())
            if step + 1 < n:
                logits = model(nxt.view(1, 1), cache=cache)

    cache = make_cache(model, len(prompt_ids) + n)
    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=prompt_ids,
        sampler=Sampler(SamplingParams(temperature=0.0), device=DEVICE),
        config=GenerationConfig(max_new_tokens=n, ignore_eos=True),
        cache=cache,
    )

    assert result.token_ids == want
    assert result.stop_reason == "length"
    assert result.text == tok.decode(want)
    assert result.new_tokens == n
    assert result.decode_steps == n - 1
    # The final token is sampled but never fed back.
    assert cache.length == len(prompt_ids) + n - 1


# -------------------------------------------------------------- stopping


def test_max_new_tokens_caps_the_loop(model, tok):
    prompt_ids = tok.encode(PROMPT)
    ids = SCRIPT[:5]
    cache = make_cache(model, len(prompt_ids) + 5)

    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=prompt_ids,
        sampler=ScriptedSampler(ids),
        config=GenerationConfig(max_new_tokens=5, ignore_eos=True),
        cache=cache,
    )

    assert result.token_ids == ids
    assert result.new_tokens == 5
    assert result.stop_reason == "length"
    assert result.decode_steps == 4
    assert cache.length == len(prompt_ids) + 4


def test_eos_on_first_token_stops_empty(model, tok):
    eos = next(iter(tok.eos_token_ids))
    prompt_ids = tok.encode(PROMPT)
    cache = make_cache(model, len(prompt_ids) + 4)

    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=prompt_ids,
        sampler=ScriptedSampler([eos]),
        config=GenerationConfig(max_new_tokens=4),
        cache=cache,
    )

    assert result.token_ids == []
    assert result.text == ""
    assert result.stop_reason == "eos"
    assert result.decode_steps == 0
    assert cache.length == len(prompt_ids)


def test_eos_is_not_appended_or_fed_to_the_cache(model, tok):
    eos = next(iter(tok.eos_token_ids))
    prompt_ids = tok.encode(PROMPT)
    cache = make_cache(model, len(prompt_ids) + 4)

    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=prompt_ids,
        sampler=ScriptedSampler([SCRIPT[0], eos]),
        config=GenerationConfig(max_new_tokens=4),
        cache=cache,
    )

    assert result.token_ids == [SCRIPT[0]]
    assert result.stop_reason == "eos"
    assert result.decode_steps == 1
    # SCRIPT[0] was fed back; the EOS was not.
    assert cache.length == len(prompt_ids) + 1


def test_extra_stop_token_ids_stop_the_loop(model, tok):
    prompt_ids = tok.encode(PROMPT)

    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=prompt_ids,
        sampler=ScriptedSampler([SCRIPT[0], SCRIPT[1]]),
        config=GenerationConfig(
            max_new_tokens=4, extra_stop_token_ids=frozenset({SCRIPT[1]})
        ),
    )

    assert result.token_ids == [SCRIPT[0]]
    assert result.stop_reason == "eos"


def test_ignore_eos_runs_to_the_limit(model, tok):
    eos = next(iter(tok.eos_token_ids))
    prompt_ids = tok.encode(PROMPT)

    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=prompt_ids,
        sampler=ScriptedSampler([eos, SCRIPT[0]]),
        config=GenerationConfig(max_new_tokens=2, ignore_eos=True),
    )

    assert result.token_ids == [eos, SCRIPT[0]]
    assert result.stop_reason == "length"


def test_zero_new_tokens_returns_empty(model, tok):
    prompt_ids = tok.encode(PROMPT)
    cache = make_cache(model, len(prompt_ids))

    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=prompt_ids,
        sampler=ScriptedSampler([]),
        config=GenerationConfig(max_new_tokens=0),
        cache=cache,
    )

    assert result.token_ids == []
    assert result.text == ""
    assert result.ttft_s == 0.0
    assert result.itl_s == 0.0
    assert result.decode_steps == 0
    assert cache.length == len(prompt_ids)


# -------------------------------------------------------------- streaming


def test_streaming_chunks_concatenate_to_the_text(model, tok):
    text = "Hello, world!"
    ids = tok.encode(text)
    assert len(ids) <= 8

    chunks: list[str] = []
    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=tok.encode(PROMPT),
        sampler=ScriptedSampler(ids),
        config=GenerationConfig(max_new_tokens=len(ids), ignore_eos=True),
        on_token=chunks.append,
    )

    assert "".join(chunks) == result.text
    assert result.text == tok.decode(ids)


def test_multibyte_text_has_no_replacement_characters(model, tok):
    text = "héllo 世界"
    ids = tok.encode(text)

    chunks: list[str] = []
    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=tok.encode(PROMPT),
        sampler=ScriptedSampler(ids),
        config=GenerationConfig(max_new_tokens=len(ids), ignore_eos=True),
        on_token=chunks.append,
    )

    assert "\ufffd" not in result.text
    assert "".join(chunks) == result.text
    assert result.text == text


def test_history_is_prompt_then_generated(model, tok):
    """Repetition penalty must see the prompt on the very first sample."""
    prompt_ids = tok.encode(PROMPT)
    scripted = ScriptedSampler(SCRIPT[:3])

    generate(
        model=model,
        tokenizer=tok,
        prompt_ids=prompt_ids,
        sampler=scripted,
        config=GenerationConfig(max_new_tokens=3, ignore_eos=True),
    )

    assert scripted.histories[0] == [prompt_ids]
    assert scripted.histories[1] == [prompt_ids + SCRIPT[:1]]
    assert scripted.histories[2] == [prompt_ids + SCRIPT[:2]]


# ----------------------------------------------------------- reproducibility


def test_seeded_sampling_is_reproducible(model, tok):
    prompt_ids = tok.encode(PROMPT)
    params = SamplingParams(temperature=0.6, top_k=20, top_p=0.95, seed=7)
    config = GenerationConfig(max_new_tokens=8, ignore_eos=True)

    a = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=prompt_ids,
        sampler=Sampler(params, device=DEVICE),
        config=config,
    )
    b = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=prompt_ids,
        sampler=Sampler(params, device=DEVICE),
        config=config,
    )

    assert a.token_ids == b.token_ids
    assert a.text == b.text


# --------------------------------------------------------------- validation


def test_negative_max_new_tokens_raises():
    with pytest.raises(ValueError):
        GenerationConfig(max_new_tokens=-1)


def test_cache_too_small_fails_before_prefill(model, tok):
    prompt_ids = tok.encode(PROMPT)
    cache = make_cache(model, len(prompt_ids) + 3)  # four new tokens needed

    with pytest.raises(ValueError, match="capacity"):
        generate(
            model=model,
            tokenizer=tok,
            prompt_ids=prompt_ids,
            sampler=ScriptedSampler(SCRIPT),
            config=GenerationConfig(max_new_tokens=4),
            cache=cache,
        )

    assert cache.length == 0


def test_cache_dtype_must_match_the_model(model, tok):
    prompt_ids = tok.encode(PROMPT)
    cache = make_cache(model, len(prompt_ids) + 4, dtype=torch.float16)

    with pytest.raises(ValueError, match="dtype"):
        generate(
            model=model,
            tokenizer=tok,
            prompt_ids=prompt_ids,
            sampler=ScriptedSampler(SCRIPT),
            config=GenerationConfig(max_new_tokens=4),
            cache=cache,
        )

    assert cache.length == 0


def test_cache_batch_must_be_one(model, tok):
    prompt_ids = tok.encode(PROMPT)
    cache = KVCache(
        model.config,
        batch_size=2,
        max_seq_len=len(prompt_ids) + 4,
        device=DEVICE,
        dtype=torch.float32,
    )

    with pytest.raises(ValueError, match="batch"):
        generate(
            model=model,
            tokenizer=tok,
            prompt_ids=prompt_ids,
            sampler=ScriptedSampler(SCRIPT),
            config=GenerationConfig(max_new_tokens=4),
            cache=cache,
        )


def test_empty_prompt_raises(model, tok):
    with pytest.raises(ValueError, match="prompt"):
        generate(
            model=model,
            tokenizer=tok,
            prompt_ids=[],
            sampler=ScriptedSampler([]),
            config=GenerationConfig(max_new_tokens=1),
        )


# ------------------------------------------------------------------- stats


def test_stats_are_ordered_and_consistent(model, tok):
    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=tok.encode(PROMPT),
        sampler=ScriptedSampler(SCRIPT[:3]),
        config=GenerationConfig(max_new_tokens=3, ignore_eos=True),
    )

    assert result.prefill_s > 0
    assert result.ttft_s >= result.prefill_s
    assert result.decode_s > 0
    assert result.decode_tps > 0
    assert result.decode_steps == 2
    assert result.new_tokens == 3


def test_cache_is_allocated_when_not_supplied(model, tok):
    result = generate(
        model=model,
        tokenizer=tok,
        prompt_ids=tok.encode(PROMPT),
        sampler=Sampler(SamplingParams(temperature=0.0), device=DEVICE),
        config=GenerationConfig(max_new_tokens=2, ignore_eos=True),
    )

    assert result.new_tokens == 2
    assert result.stop_reason == "length"


# --------------------------------------------------------------------- CLI


def test_cli_help_runs():
    proc = subprocess.run(
        [sys.executable, "scripts/generate.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
