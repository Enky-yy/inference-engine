"""Stage 6b: the scheduler.

Two layers:

- A deterministic fake model exercises scheduling itself -- admission, one
  batched decode, completion, slot compaction -- without loading 0.6 B
  weights.  This is where the loop bugs live.
- A gated fp32 run compares `generate_batch` against the stage-5 `generate`
  oracle, row by row.  That is the real invariance gate; bf16 is not used
  because batched GEMM changes logits enough to flip an occasional argmax.
"""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch

from engine.config import ModelConfig
from engine.generate import GenerationConfig, generate
from engine.loader import load_weights
from engine.model import Model
from engine.sampler import Sampler, SamplingParams
from engine.scheduler import Scheduler, generate_batch
from engine.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

requires_model = pytest.mark.skipif(
    not (MODEL_DIR / "config.json").exists(),
    reason="run scripts/download_model.py first",
)


# --------------------------------------------------------------- fake model


TINY_CONFIG = ModelConfig(
    model_id="tiny",
    hidden_size=16,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=8,
    intermediate_size=32,
    vocab_size=64,
    max_position_embeddings=256,
    rms_norm_eps=1e-6,
    rope_theta=10_000.0,
    tie_word_embeddings=True,
    dtype="float32",
    has_qk_norm=False,
)


class FakeModel:
    """Next token is `(input + 1) % vocab`, so greedy output is predictable."""

    def __init__(self, config: ModelConfig = TINY_CONFIG):
        self.config = config
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.forwards: list[tuple[int, int]] = []

    def __call__(
        self,
        input_ids,
        position_ids=None,
        cache=None,
        hidden_states_out=None,
        logits_to_keep=None,
    ):
        batch, length = input_ids.shape
        self.forwards.append((batch, length))

        if cache is not None:
            cache.advance(length)

        logits = torch.zeros(
            batch, length, self.config.vocab_size, device=self.device
        )
        target = (input_ids[:, -1] + 1) % self.config.vocab_size
        logits[torch.arange(batch, device=self.device), -1, target] = 10.0

        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:]
        return logits


class FakeTokenizer:
    eos_token_ids = frozenset({63})

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr(ord("a") + int(i) % 26) for i in ids)


def greedy() -> Sampler:
    return Sampler(SamplingParams(temperature=0.0))


def make_scheduler(max_batch_size: int = 4, max_seq_len: int = 64):
    model = FakeModel()
    tokenizer = FakeTokenizer()
    scheduler = Scheduler(
        model,
        tokenizer,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
    )
    return scheduler, model, tokenizer


# ------------------------------------------------------------ schedule shape


def test_results_are_returned_in_add_order():
    scheduler, _, _ = make_scheduler()
    prompts = [[1, 2, 3], [10, 11], [20]]
    config = GenerationConfig(max_new_tokens=4, ignore_eos=True)

    ids = [scheduler.add(p, greedy(), config) for p in prompts]
    results = scheduler.run()

    assert ids == [0, 1, 2]
    assert [r.token_ids for r in results] == [
        [4, 5, 6, 7],
        [12, 13, 14, 15],
        [21, 22, 23, 24],
    ]
    assert all(r.stop_reason == "length" for r in results)


def test_active_rows_share_one_decode_forward():
    scheduler, model, _ = make_scheduler()
    for prompt in ([1], [2], [3]):
        scheduler.add(
            prompt, greedy(), GenerationConfig(max_new_tokens=2, ignore_eos=True)
        )
    scheduler.run()

    # Three serial prefills, then exactly one B=3 decode.
    assert model.forwards == [(1, 1), (1, 1), (1, 1), (3, 1)]


def test_max_batch_size_one_serialises_without_changing_output():
    scheduler, model, _ = make_scheduler(max_batch_size=1)
    for prompt in ([1], [2]):
        scheduler.add(
            prompt, greedy(), GenerationConfig(max_new_tokens=3, ignore_eos=True)
        )
    results = scheduler.run()

    assert all(batch == 1 for batch, _ in model.forwards)
    assert [r.token_ids for r in results] == [[2, 3, 4], [3, 4, 5]]


def test_mid_batch_completion_keeps_slots_compact():
    """A row that finishes first must not leave a hole in the active list."""
    scheduler, _, _ = make_scheduler(max_batch_size=3)
    configs = [
        GenerationConfig(max_new_tokens=2, ignore_eos=True),
        GenerationConfig(max_new_tokens=5, ignore_eos=True),
        GenerationConfig(max_new_tokens=5, ignore_eos=True),
    ]
    for prompt, config in zip(([1], [2], [3]), configs):
        scheduler.add(prompt, greedy(), config)

    scheduler.step()  # row 0 finishes in this step's decode

    assert len(scheduler.active) == 2
    assert [r.slot for r in scheduler.active] == list(range(len(scheduler.active)))
    assert scheduler.cache.num_slots == len(scheduler.active)

    results = scheduler.run()
    assert [len(r.token_ids) for r in results] == [2, 5, 5]


def test_eos_finishes_one_row_without_touching_its_neighbours():
    scheduler, _, _ = make_scheduler()
    # FakeModel emits (last + 1); 62 -> 63, which FakeTokenizer calls EOS.
    prompts = [[1], [62], [2]]
    configs = [GenerationConfig(max_new_tokens=3) for _ in prompts]
    for prompt, config in zip(prompts, configs):
        scheduler.add(prompt, greedy(), config)

    first, middle, last = scheduler.run()

    assert middle.token_ids == []
    assert middle.stop_reason == "eos"
    assert middle.decode_steps == 0

    assert first.token_ids == [2, 3, 4]
    assert last.token_ids == [3, 4, 5]


def test_streaming_is_per_request():
    scheduler, _, _ = make_scheduler()
    streams: list[list[str]] = [[], [], []]

    for i, prompt in enumerate(([1], [2], [3])):
        scheduler.add(
            prompt,
            greedy(),
            GenerationConfig(max_new_tokens=4, ignore_eos=True),
            on_token=streams[i].append,
        )
    results = scheduler.run()

    for stream, result in zip(streams, results):
        assert "".join(stream) == result.text
    assert len({r.text for r in results}) == 3


def test_zero_new_tokens_skips_the_model():
    scheduler, model, _ = make_scheduler()

    request_id = scheduler.add([1, 2], greedy(), GenerationConfig(max_new_tokens=0))
    results = scheduler.run()

    assert model.forwards == []
    assert results == [scheduler.results[request_id]]
    assert results[0].token_ids == []
    assert results[0].stop_reason == "length"
    assert results[0].queue_s == 0.0
    assert scheduler.cache.num_slots == 0


def test_queue_time_is_non_negative():
    scheduler, _, _ = make_scheduler(max_batch_size=3)
    for prompt in ([1], [2], [3]):
        scheduler.add(
            prompt, greedy(), GenerationConfig(max_new_tokens=2, ignore_eos=True)
        )

    queues = [r.queue_s for r in scheduler.run()]

    assert all(q >= 0.0 for q in queues)
    assert queues[0] <= queues[-1]


def test_seeded_sampling_is_reproducible():
    def run_once() -> list[list[int]]:
        scheduler, _, _ = make_scheduler()
        prompts = [[1], [17], [33]]
        for prompt in prompts:
            scheduler.add(
                prompt,
                Sampler(SamplingParams(temperature=0.7, top_k=5, seed=3)),
                GenerationConfig(max_new_tokens=6, ignore_eos=True),
            )
        return [r.token_ids for r in scheduler.run()]

    assert run_once() == run_once()


def test_history_starts_with_the_prompt_and_grows():
    scheduler, _, _ = make_scheduler()
    scheduler.add(
        [1, 2],
        Sampler(SamplingParams(temperature=0.0, repetition_penalty=1.2)),
        GenerationConfig(max_new_tokens=3, ignore_eos=True),
    )
    request = scheduler.pending[-1]

    assert scheduler._history(request).tolist() == [[1, 2]]

    request.generated.append(3)
    request.history_ids.append(3)
    assert scheduler._history(request).tolist() == [[1, 2, 3]]


def test_history_is_skipped_when_penalty_is_one():
    scheduler, _, _ = make_scheduler()
    scheduler.add([1, 2], greedy(), GenerationConfig(max_new_tokens=3))
    request = scheduler.pending[-1]

    assert scheduler._history(request) is None


def test_public_exports():
    import engine

    assert engine.Scheduler is Scheduler
    assert engine.generate_batch is generate_batch


def test_empty_batch_returns_empty():
    scheduler, model, tokenizer = make_scheduler()
    assert scheduler.run() == []
    assert generate_batch(model, tokenizer, [], []) == []


# ------------------------------------------------------------------ errors


def test_add_rejects_an_empty_prompt():
    scheduler, _, _ = make_scheduler()
    with pytest.raises(ValueError, match="prompt"):
        scheduler.add([], greedy())


def test_add_rejects_prompt_plus_new_tokens_over_capacity():
    scheduler, _, _ = make_scheduler(max_seq_len=8)
    with pytest.raises(ValueError, match="max_seq_len"):
        scheduler.add([1, 2, 3, 4], greedy(), GenerationConfig(max_new_tokens=5))


def test_scheduler_rejects_zero_batch_size():
    with pytest.raises(ValueError, match="max_batch_size"):
        Scheduler(FakeModel(), FakeTokenizer(), max_batch_size=0)


def test_generate_batch_validates_list_lengths():
    model, tokenizer = FakeModel(), FakeTokenizer()

    with pytest.raises(ValueError, match="samplers"):
        generate_batch(model, tokenizer, [[1]], [])
    with pytest.raises(ValueError, match="configs"):
        generate_batch(model, tokenizer, [[1]], [greedy()], configs=[])
    with pytest.raises(ValueError, match="on_token"):
        generate_batch(
            model,
            tokenizer,
            [[1]],
            [greedy()],
            on_token=[lambda chunk: None, lambda chunk: None],
        )


# ------------------------------------------------------- stage-5 oracle gate


@pytest.fixture(scope="module")
def real_model():
    weights = load_weights(MODEL_DIR, device=DEVICE, dtype="float32")
    model = Model(weights)
    yield model

    del model, weights
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def real_tokenizer():
    return Tokenizer(MODEL_DIR)


def solo_results(model, tokenizer, prompts, configs):
    params = SamplingParams(temperature=0.0)
    return [
        generate(
            model,
            tokenizer,
            prompt,
            Sampler(params, device=DEVICE),
            config,
        )
        for prompt, config in zip(prompts, configs)
    ]


def assert_matches_solo(batched, solo):
    assert len(batched) == len(solo)
    for batch, single in zip(batched, solo):
        assert batch.token_ids == single.token_ids
        assert batch.text == single.text
        assert batch.stop_reason == single.stop_reason
        assert batch.decode_steps == single.decode_steps


@requires_model
def test_generate_batch_matches_generate_row_by_row(real_model, real_tokenizer):
    prompts = [
        real_tokenizer.encode("Hello"),
        real_tokenizer.encode("The capital of France is"),
        real_tokenizer.encode("Write a haiku about the sea:"),
    ]
    config = GenerationConfig(max_new_tokens=6, ignore_eos=True)

    solo = solo_results(real_model, real_tokenizer, prompts, [config] * len(prompts))
    batched = generate_batch(
        real_model,
        real_tokenizer,
        prompts,
        [Sampler(SamplingParams(temperature=0.0), device=DEVICE) for _ in prompts],
        [config] * len(prompts),
    )

    assert_matches_solo(batched, solo)


@requires_model
def test_mixed_caps_and_ragged_prompts_match_solo(real_model, real_tokenizer):
    prompts = [
        real_tokenizer.encode("Hello"),
        real_tokenizer.encode("Explain KV caching in one sentence."),
        real_tokenizer.encode("1 2 3 4 5 6 7 8 9 10 11 12"),
    ]
    configs = [
        GenerationConfig(max_new_tokens=3, ignore_eos=True),
        GenerationConfig(max_new_tokens=5, ignore_eos=True),
        GenerationConfig(max_new_tokens=2, ignore_eos=True),
    ]

    solo = solo_results(real_model, real_tokenizer, prompts, configs)
    batched = generate_batch(
        real_model,
        real_tokenizer,
        prompts,
        [Sampler(SamplingParams(temperature=0.0), device=DEVICE) for _ in prompts],
        configs,
        max_batch_size=2,  # forces admission across steps
    )

    assert_matches_solo(batched, solo)


@requires_model
def test_repetition_penalty_is_per_request(real_model, real_tokenizer):
    """Each row must be penalised against its own history, not its neighbours'."""
    prompts = [
        real_tokenizer.encode("Hello"),
        real_tokenizer.encode("The capital of France is"),
    ]
    params = SamplingParams(temperature=0.0, repetition_penalty=1.3)
    config = GenerationConfig(max_new_tokens=5, ignore_eos=True)

    solo = [
        generate(
            real_model,
            real_tokenizer,
            prompt,
            Sampler(params, device=DEVICE),
            config,
        )
        for prompt in prompts
    ]
    batched = generate_batch(
        real_model,
        real_tokenizer,
        prompts,
        [Sampler(params, device=DEVICE) for _ in prompts],
        [config] * len(prompts),
    )

    assert_matches_solo(batched, solo)


@requires_model
def test_extra_stop_token_finishes_one_row_at_prefill(real_model, real_tokenizer):
    quiet = real_tokenizer.encode("Hello")
    stopped = real_tokenizer.encode("The capital of France is")

    first = generate(
        real_model,
        real_tokenizer,
        stopped,
        Sampler(SamplingParams(temperature=0.0), device=DEVICE),
        GenerationConfig(max_new_tokens=1, ignore_eos=True),
    ).token_ids[0]

    configs = [
        GenerationConfig(max_new_tokens=4, ignore_eos=True),
        GenerationConfig(
            max_new_tokens=4, extra_stop_token_ids=frozenset({first})
        ),
    ]

    solo = solo_results(real_model, real_tokenizer, [quiet], [configs[0]])[0]
    quiet_result, stopped_result = generate_batch(
        real_model,
        real_tokenizer,
        [quiet, stopped],
        [Sampler(SamplingParams(temperature=0.0), device=DEVICE) for _ in range(2)],
        configs,
    )

    assert quiet_result.token_ids == solo.token_ids
    assert quiet_result.text == solo.text
    assert quiet_result.stop_reason == solo.stop_reason
    assert quiet_result.decode_steps == solo.decode_steps

    assert stopped_result.token_ids == []
    assert stopped_result.text == ""
    assert stopped_result.stop_reason == "eos"
    assert stopped_result.decode_steps == 0
