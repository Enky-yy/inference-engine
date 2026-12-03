"""Stage 6b: the per-request state machine.

`SequenceState.accept` is where stage 5's append / stop / stream rules now
live, so the truth table is worth pinning directly.  No model is needed: a
fake decoder and a real `GenerationConfig` are enough.
"""

from __future__ import annotations

import pytest

from engine.batching import SequenceState
from engine.generate import GenerationConfig
from engine.sampler import Sampler, SamplingParams

EOS = 9


class FakeDecoder:
    """Deterministic stand-in for IncrementalDecoder."""

    def __init__(self, tail: str = ""):
        self.pushed: list[int] = []
        self.tail = tail

    def push(self, token_id: int) -> str:
        self.pushed.append(token_id)
        return f"<{token_id}>"

    def flush(self) -> str:
        return self.tail


def make_state(
    *,
    max_new_tokens: int = 3,
    ignore_eos: bool = False,
    extra_stop_token_ids: frozenset[int] = frozenset(),
    tail: str = "",
    on_token=None,
) -> SequenceState:
    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        ignore_eos=ignore_eos,
        extra_stop_token_ids=extra_stop_token_ids,
    )
    stop_ids = set() if ignore_eos else {EOS} | set(extra_stop_token_ids)
    return SequenceState(
        request_id=0,
        prompt_ids=[1, 2],
        sampler=Sampler(SamplingParams(temperature=0.0)),
        config=config,
        stop_ids=stop_ids,
        decoder=FakeDecoder(tail=tail),
        on_token=on_token,
        arrival_at=0.0,
        history_ids=[1, 2],
    )


# ------------------------------------------------------------- normal tokens


def test_normal_token_is_appended_streamed_and_fed():
    chunks: list[str] = []
    state = make_state(max_new_tokens=3, on_token=chunks.append)

    state.accept(4, now=1.0)

    assert state.generated == [4]
    assert state.history_ids == [1, 2, 4]
    assert state.next_token == 4
    assert state.finished is False
    assert state.chunks == ["<4>"]
    assert chunks == ["<4>"]


def test_accept_never_changes_decode_steps():
    """decode_steps counts forwards, so it is the scheduler's job, not accept's."""
    state = make_state()
    state.decode_steps = 7

    state.accept(4, now=1.0)

    assert state.decode_steps == 7


# ---------------------------------------------------------------------- EOS


def test_eos_is_not_appended_streamed_or_fed():
    chunks: list[str] = []
    state = make_state(max_new_tokens=3, on_token=chunks.append)

    state.accept(EOS, now=1.0)

    assert state.generated == []
    assert state.history_ids == [1, 2]
    assert state.next_token is None
    assert state.finished is True
    assert state.stop_reason == "eos"
    assert state.chunks == []
    assert chunks == []


def test_eos_after_a_token_keeps_the_previous_output():
    state = make_state(max_new_tokens=3)
    state.accept(4, now=1.0)
    state.accept(EOS, now=2.0)

    assert state.generated == [4]
    assert state.stop_reason == "eos"
    assert state.finished is True
    assert state.next_token is None


def test_extra_stop_ids_are_honoured():
    state = make_state(max_new_tokens=3, extra_stop_token_ids=frozenset({7}))

    state.accept(7, now=1.0)

    assert state.generated == []
    assert state.stop_reason == "eos"
    assert state.finished is True


def test_ignore_eos_runs_to_the_limit():
    state = make_state(max_new_tokens=1, ignore_eos=True)

    state.accept(EOS, now=1.0)

    assert state.generated == [EOS]
    assert state.stop_reason == "length"
    assert state.finished is True


# --------------------------------------------------------------- length cap


def test_length_cap_appends_but_does_not_feed():
    state = make_state(max_new_tokens=2)
    state.accept(4, now=1.0)
    assert state.next_token == 4

    state.accept(5, now=2.0)

    assert state.generated == [4, 5]
    assert state.next_token is None
    assert state.finished is True
    assert state.stop_reason == "length"


def test_length_cap_on_the_first_token():
    state = make_state(max_new_tokens=1)

    state.accept(4, now=1.0)

    assert state.generated == [4]
    assert state.next_token is None
    assert state.decode_steps == 0
    assert state.finished is True


# -------------------------------------------------------------- streaming


def test_flush_tail_is_streamed_on_finish():
    chunks: list[str] = []
    state = make_state(max_new_tokens=1, tail="!", on_token=chunks.append)

    state.accept(4, now=1.0)

    assert state.result().text == "<4>!"
    assert chunks == ["<4>", "!"]


def test_result_text_excludes_eos():
    state = make_state(max_new_tokens=3)
    state.accept(4, now=1.0)
    state.accept(EOS, now=2.0)

    result = state.result()

    assert result.token_ids == [4]
    assert result.text == "<4>"
    assert result.stop_reason == "eos"
    assert result.new_tokens == 1


# ------------------------------------------------------------------ timing


def test_queue_s_uses_arrival_and_prefill_start():
    state = make_state()
    assert state.queue_s == 0.0

    state.prefill_started_at = 0.25
    assert state.queue_s == pytest.approx(0.25)

    # A request that never prefills (max_new_tokens=0) has no queue time.
    state.prefill_started_at = None
    assert state.queue_s == 0.0


def test_result_without_decode_steps_has_zero_itl():
    state = make_state(max_new_tokens=1)
    state.prefill_started_at = 0.25
    state.prefill_s = 0.25
    state.accept(4, now=1.0)

    result = state.result()

    assert result.decode_steps == 0
    assert result.itl_s == 0.0
    assert result.ttft_s == pytest.approx(1.0)
    assert result.queue_s == pytest.approx(0.25)
    assert result.prefill_s == pytest.approx(0.25)


def test_result_itl_divides_by_decode_steps():
    state = make_state(max_new_tokens=3)
    state.prefill_started_at = 0.25
    state.prefill_s = 0.25
    state.decode_steps = 2

    state.accept(4, now=1.0)  # first token
    state.accept(5, now=1.5)  # last token

    result = state.result()

    assert result.itl_s == pytest.approx((1.5 - 1.0) / 2)
    assert result.decode_s == pytest.approx(0.5)
    assert result.decode_tps == pytest.approx(4.0)
    assert result.ttft_s == pytest.approx(1.0)
    assert result.text == "<4><5>"
