"""Token sampling from logits.

Stage 4: turn [B, V] logits into [B, 1] token ids.

Order matches HuggingFace's generate pipeline:
    repetition penalty -> temperature -> top-k -> top-p -> softmax -> draw
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "SamplingParams",
    "Sampler",
    "apply_repetition_penalty",
    "apply_temperature",
    "top_k_filter",
    "top_p_filter",
]


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.6  # 0 means greedy
    top_k: int = 20  # 0 disables
    top_p: float = 0.95  # 1.0 disables
    repetition_penalty: float = 1.0  # 1.0 disables
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0 (0 = greedy)")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0 (0 disables)")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if self.repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be >= 1")


def apply_repetition_penalty(
    logits: torch.Tensor,
    history: torch.Tensor | None,
    penalty: float,
) -> torch.Tensor:
    """logits [B, V], history [B, H] -> new [B, V].

    A token is penalized once, no matter how many times it appeared.
    """

    if penalty == 1.0 or history is None or history.numel() == 0:
        return logits

    history = history.to(device=logits.device, dtype=torch.long)
    if history.dim() == 1:
        # One shared history, applied to every batch row.
        history = history.unsqueeze(0).expand(logits.shape[0], -1)

    if history.min() < 0 or history.max() >= logits.shape[-1]:
        raise ValueError("history contains an id outside the vocabulary")

    out = logits.clone()
    values = out.gather(1, history)
    values = torch.where(values < 0, values * penalty, values / penalty)
    out.scatter_(1, history, values)
    return out


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 1.0:
        return logits
    return logits / temperature


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    kth = torch.topk(logits, k, dim=-1).values[..., -1, None]
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    if p >= 1.0:
        return logits

    sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=False)
    cumprobs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)

    remove = cumprobs <= (1.0 - p)
    remove[..., -1:] = False

    remove = remove.scatter(-1, sorted_idx, remove)
    return logits.masked_fill(remove, float("-inf"))


class Sampler:
    def __init__(
        self, params: SamplingParams, device: torch.device | str | None = None
    ):
        self.params = params
        # None = adopt the logits' device on the first sampled call.
        self.device = torch.device(device) if device is not None else None
        self.generator: torch.Generator | None = None

    def _ensure_generator(self, device: torch.device) -> None:
        if self.generator is None:
            target = self.device if self.device is not None else device
            self.generator = torch.Generator(device=target)
            if self.params.seed is not None:
                self.generator.manual_seed(self.params.seed)

        if self.generator.device.type != device.type:
            raise ValueError(
                f"sampler generator is on {self.generator.device} but logits are on "
                f"{device}; construct Sampler(..., device={device})"
            )

    @torch.inference_mode()
    def __call__(
        self, logits: torch.Tensor, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        """logits [B, V] -> token ids [B, 1]."""
        if logits.dim() != 2:
            raise ValueError(f"expected [B, V] logits, got {tuple(logits.shape)}")

        p = self.params
        scores = logits.to(torch.float32)

        if p.repetition_penalty != 1.0:
            scores = apply_repetition_penalty(scores, history, p.repetition_penalty)

        if p.temperature == 0.0:
            return scores.argmax(dim=-1, keepdim=True)

        scores = apply_temperature(scores, p.temperature)
        scores = top_k_filter(scores, p.top_k)
        scores = top_p_filter(scores, p.top_p)

        probs = torch.softmax(scores, dim=-1)
        self._ensure_generator(probs.device)
        return torch.multinomial(probs, num_samples=1, generator=self.generator)
