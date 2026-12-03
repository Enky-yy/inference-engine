"""Stage 6b: one request's state, plus the stage-5 rules as methods.

`accept` is the single place where "append? stream? feed back?" is decided.
The scheduler only decides *when* a token is sampled; this class decides what
happens to it, exactly as `generate` did for one sequence.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .generate import GenerationConfig, GenerationResult
from .sampler import Sampler
from .tokenizer import IncrementalDecoder


@dataclass
class SequenceState:
    # ---- fixed at add() time -------------------------------------------
    request_id: int
    prompt_ids: list[int]
    sampler: Sampler  # one per request: own RNG, own penalty history
    config: GenerationConfig
    stop_ids: set[int]
    decoder: IncrementalDecoder
    on_token: Callable[[str], None] | None
    arrival_at: float

    # ---- mutable, changed by the scheduler ------------------------------
    slot: int = -1
    generated: list[int] = field(default_factory=list)
    history_ids: list[int] = field(default_factory=list)  # prompt + generated
    chunks: list[str] = field(default_factory=list)
    next_token: int | None = None  # the token to feed on the next decode
    first_token_at: float | None = None
    last_token_at: float | None = None
    prefill_started_at: float | None = None
    prefill_s: float = 0.0
    decode_steps: int = 0
    stop_reason: str = "length"
    finished: bool = False

    def accept(self, token_id: int, now: float) -> None:
        self.next_token = None

        if self.first_token_at is None:
            self.first_token_at = now
        self.last_token_at = now

        # EOS: not appended, not streamed, not fed back.
        if token_id in self.stop_ids:
            self.stop_reason = "eos"
            self._finish()
            return

        self.generated.append(token_id)
        self.history_ids.append(token_id)

        chunk = self.decoder.push(token_id)
        if chunk:
            self.chunks.append(chunk)
            if self.on_token is not None:
                self.on_token(chunk)

        # Length cap: appended, but NOT fed back.
        if len(self.generated) >= self.config.max_new_tokens:
            self.stop_reason = "length"
            self._finish()
            return

        # Only a token that will be fed becomes next_token.
        self.next_token = token_id

    def _finish(self) -> None:
        tail = self.decoder.flush()  # S5 flushes after the loop
        if tail:
            self.chunks.append(tail)
            if self.on_token is not None:
                self.on_token(tail)
        self.finished = True

    @property
    def queue_s(self) -> float:
        if self.prefill_started_at is None:
            return 0.0
        return self.prefill_started_at - self.arrival_at

    def result(self) -> GenerationResult:
        if (
            self.first_token_at is None
            or self.last_token_at is None
            or self.decode_steps == 0
        ):
            itl_s = 0.0
        else:
            itl_s = (self.last_token_at - self.first_token_at) / self.decode_steps

        return GenerationResult(
            token_ids=list(self.generated),
            text="".join(self.chunks),
            stop_reason=self.stop_reason,
            prompt_tokens=len(self.prompt_ids),
            prefill_s=self.prefill_s,
            ttft_s=(
                self.first_token_at - self.arrival_at
                if self.first_token_at is not None
                else 0.0
            ),
            itl_s=itl_s,
            decode_steps=self.decode_steps,
            queue_s=self.queue_s,
        )
