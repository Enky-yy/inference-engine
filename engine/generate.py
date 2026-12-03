"""Stage 5: the generation loop.

    prompt ids --prefill--> KV cache --logits--> sample --> token
                               ^                           |
                               +------ decode one <-------+

The arithmetic already exists (stages 2-4).  What is new here is ordering:
what gets sampled, what gets appended, what gets fed back, and when to stop.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from .cache import KVCache
from .model import Model
from .sampler import Sampler
from .tokenizer import IncrementalDecoder, Tokenizer

__all__ = ["GenerationConfig", "GenerationResult", "generate"]


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 128
    extra_stop_token_ids: frozenset[int] = frozenset()
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")


@dataclass
class GenerationResult:
    token_ids: list[int]  # generated only; EOS excluded
    text: str  # generated only; prompt excluded
    stop_reason: str  # "eos" | "length"
    prompt_tokens: int
    prefill_s: float
    ttft_s: float
    itl_s: float  # mean inter-token latency over the decode forwards
    decode_steps: int  # decode forwards actually executed
    queue_s: float = 0.0  # time spent waiting for a slot (stage 6+)

    @property
    def new_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def decode_s(self) -> float:
        """Total time spent in the decode loop (prefill excluded)."""
        return self.itl_s * self.decode_steps

    @property
    def decode_tps(self) -> float:
        return 1.0 / self.itl_s if self.itl_s > 0 else 0.0


def _sync(device: torch.device) -> None:
    """GPU work is asynchronous; timings need a barrier."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def generate(
    model: Model,
    tokenizer: Tokenizer,
    prompt_ids: list[int],
    sampler: Sampler,
    config: GenerationConfig | None = None,
    cache: KVCache | None = None,
    on_token: Callable[[str], None] | None = None,
) -> GenerationResult:
    if not prompt_ids:
        raise ValueError("prompt must contain at least one token")
    if config is None:
        config = GenerationConfig()

    if cache is None:
        cache = KVCache(
            model.config,
            batch_size=1,
            max_seq_len=len(prompt_ids) + config.max_new_tokens,
            device=model.device,
            dtype=model.dtype,
        )
    else:
        if cache.batch_size != 1:
            raise ValueError("generate() handles one sequence; cache batch must be 1")
        if cache.dtype != model.dtype:
            raise ValueError(
                f"cache dtype {cache.dtype} does not match model dtype {model.dtype}"
            )
        if cache.device != model.device:
            raise ValueError(
                f"cache device {cache.device} does not match model device {model.device}"
            )
        needed = cache.length + len(prompt_ids) + config.max_new_tokens
        if needed > cache.max_seq_len:
            raise ValueError(
                f"cache capacity {cache.max_seq_len} is too small for "
                f"{cache.length} existing + {len(prompt_ids)} prompt + "
                f"{config.max_new_tokens} new tokens"
            )

    stop_ids: set[int] = set()
    if not config.ignore_eos:
        stop_ids = set(tokenizer.eos_token_ids)
        stop_ids |= set(config.extra_stop_token_ids)

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    generated: list[int] = []
    history_ids = list(prompt_ids)

    chunks: list[str] = []
    decoder = IncrementalDecoder(tokenizer)

    _sync(model.device)
    t0 = time.perf_counter()

    logits = model(input_ids, cache=cache)[:, -1]

    _sync(model.device)
    t_prefill = time.perf_counter()

    first_token_at: float | None = None
    last_token_at: float | None = None
    decode_steps = 0
    stop_reason = "length"

    for step in range(config.max_new_tokens):
        history = torch.tensor([history_ids], dtype=torch.long, device=model.device)
        next_id = sampler(logits, history=history).item()

        now = time.perf_counter()
        if first_token_at is None:
            first_token_at = now
        last_token_at = now

        if next_id in stop_ids:
            stop_reason = "eos"
            break

        generated.append(next_id)
        history_ids.append(next_id)

        chunk = decoder.push(next_id)
        if chunk:
            chunks.append(chunk)
            if on_token is not None:
                on_token(chunk)

        if step + 1 == config.max_new_tokens:
            break

        logits = model(
            torch.tensor([[next_id]], dtype=torch.long, device=model.device),
            cache=cache,
        )[:, -1]
        decode_steps += 1

    tail = decoder.flush()
    if tail:
        chunks.append(tail)
        if on_token is not None:
            on_token(tail)

    if first_token_at is None or last_token_at is None or decode_steps == 0:
        itl_s = 0.0
    else:
        itl_s = (last_token_at - first_token_at) / decode_steps

    return GenerationResult(
        token_ids=generated,
        text="".join(chunks),
        stop_reason=stop_reason,
        prompt_tokens=len(prompt_ids),
        prefill_s=t_prefill - t0,
        ttft_s=first_token_at - t0 if first_token_at is not None else 0.0,
        itl_s=itl_s,
        decode_steps=decode_steps,
    )

