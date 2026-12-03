"""Stage 6b: the continuous batching scheduler.

One iteration is three phases:

    admit what fits  ->  one batched decode  ->  drop finished, renumber slots

Static batching (all requests added before `run`) is just the case where every
arrival happens at step 1.  Stage 6c exercises the other case without changing
this loop.
"""

from __future__ import annotations

import time
from collections import deque

import torch

from .batching import SequenceState
from .cache import BatchKVCache
from .generate import GenerationConfig, GenerationResult, _sync
from .model import Model
from .tokenizer import IncrementalDecoder, Tokenizer


class Scheduler:
    def __init__(
        self,
        model: Model,
        tokenizer: Tokenizer,
        max_batch_size: int = 4,
        max_seq_len: int = 2048,
    ):
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        self.model = model
        self.tokenizer = tokenizer
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len

        self.cache = BatchKVCache(
            model.config,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            device=model.device,
            dtype=model.dtype,
        )
        self.pending: deque[SequenceState] = deque()
        self.active: list[SequenceState] = []
        self.results: dict[int, GenerationResult] = {}
        self._next_id = 0

    def add(self, prompt_ids, sampler, config=None, on_token=None) -> int:
        config = config or GenerationConfig()

        if not prompt_ids:
            raise ValueError("prompt must contain at least one token")
        if len(prompt_ids) + config.max_new_tokens > self.max_seq_len:
            raise ValueError(
                f"{len(prompt_ids)} prompt + {config.max_new_tokens} new tokens "
                f"exceeds max_seq_len={self.max_seq_len}"
            )

        stop_ids: set[int] = set()
        if not config.ignore_eos:
            stop_ids = set(self.tokenizer.eos_token_ids)
            stop_ids |= set(config.extra_stop_token_ids)

        req = SequenceState(
            request_id=self._next_id,
            prompt_ids=list(prompt_ids),
            sampler=sampler,
            config=config,
            stop_ids=stop_ids,
            decoder=IncrementalDecoder(self.tokenizer),
            on_token=on_token,
            arrival_at=time.perf_counter(),
            history_ids=list(prompt_ids),
        )
        self._next_id += 1

        if config.max_new_tokens == 0:
            req.stop_reason = "length"
            req.finished = True
            self.results[req.request_id] = req.result()
            return req.request_id

        self.pending.append(req)
        return req.request_id

    def step(self) -> list[int]:
        done: list[SequenceState] = []

        while self.pending and self.cache.num_slots < self.max_batch_size:
            req = self.pending.popleft()
            self._prefill(req)
            if req.finished:
                done.append(req)  # e.g. EOS was the very first token
            else:
                self.active.append(req)

        if self.active:
            self._decode(self.active)
            done.extend(r for r in self.active if r.finished)

        keep = [r.slot for r in self.active if not r.finished]
        self.active = [r for r in self.active if not r.finished]

        # Skip the copy when the survivors are already slots 0..n-1.  Otherwise
        # `select` renumbers them in `keep` order, which is `active` order.
        if keep != list(range(len(keep))) or len(keep) != self.cache.num_slots:
            self.cache.select(keep)
            for i, req in enumerate(self.active):
                req.slot = i

        for req in done:
            self.results[req.request_id] = req.result()
        return [r.request_id for r in done]

    def _prefill(self, req: SequenceState) -> None:
        req.slot = self.cache.add_slot()
        req.prefill_started_at = time.perf_counter()
        self.cache.set_rows([req.slot])

        ids = torch.tensor([req.prompt_ids], dtype=torch.long, device=self.model.device)
        logits = self.model(ids, cache=self.cache, logits_to_keep=1)[:, 0]

        _sync(self.model.device)
        req.prefill_s = time.perf_counter() - req.prefill_started_at

        token = req.sampler(logits, history=self._history(req)).item()
        req.accept(token, time.perf_counter())

    def _decode(self, rows: list[SequenceState]) -> None:
        tokens = torch.tensor(
            [[r.next_token] for r in rows],
            dtype=torch.long,
            device=self.model.device,
        )
        self.cache.set_rows([r.slot for r in rows])
        logits = self.model(tokens, cache=self.cache, logits_to_keep=1)[:, 0]

        _sync(self.model.device)

        for i, req in enumerate(rows):
            req.decode_steps += 1
            token = req.sampler(logits[i : i + 1], history=self._history(req)).item()
            req.accept(token, time.perf_counter())

    def _history(self, req: SequenceState) -> torch.Tensor | None:
        if req.sampler.params.repetition_penalty == 1.0:
            return None
        return torch.tensor(
            [req.history_ids], dtype=torch.long, device=self.model.device
        )

    def run(self) -> list[GenerationResult]:
        while self.pending or self.active:
            self.step()
        return [self.results[i] for i in sorted(self.results)]


def generate_batch(
    model,
    tokenizer,
    prompts,
    samplers,
    configs=None,
    on_token=None,
    max_batch_size=None,
    max_seq_len=None,
) -> list[GenerationResult]:
    if not prompts:
        return []
    if len(samplers) != len(prompts):
        raise ValueError("prompts and samplers must have the same length")

    if configs is None:
        configs = [GenerationConfig() for _ in prompts]
    if len(configs) != len(prompts):
        raise ValueError("prompts and configs must have the same length")

    if on_token is None:
        callbacks = [None] * len(prompts)
    elif callable(on_token):
        callbacks = [on_token] * len(prompts)
    else:
        if len(on_token) != len(prompts):
            raise ValueError("on_token must be one callable or one per prompt")
        callbacks = list(on_token)

    if max_batch_size is None:
        max_batch_size = len(prompts)
    if max_seq_len is None:
        max_seq_len = max(len(p) + c.max_new_tokens for p, c in zip(prompts, configs))

    sched = Scheduler(
        model,
        tokenizer,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
    )
    for p, s, c, cb in zip(prompts, samplers, configs, callbacks):
        sched.add(p, s, c, cb)
    return sched.run()
