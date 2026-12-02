"""KV cache: preallocated, per-layer, contiguous.

Layout: [batch, n_kv_heads, capacity, head_dim]

Why this layout:
  - head_dim innermost, so each head's vector is contiguous -- exactly what
    the q @ k^T matmul and a one-token write want to touch.
  - the capacity axis is the only one that grows, and it grows at the end,
    so the cache is one slice, not a copy.
"""

from __future__ import annotations

import torch

from .config import ModelConfig


class KVCache:
    def __init__(
        self,
        config: ModelConfig,
        batch_size: int = 1,
        max_seq_len: int = 4096,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ):
        if batch_size < 1:
            raise ValueError("batch size must be greater or equal to 1")

        self.config = config
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.device = torch.device(device)
        self.dtype = dtype
        self.length = 0  # tokens written so far

        # One buffer per layer, for K and V independently.
        # NOTE: num_key_value_heads (8), NOT num_attention_heads (16).

        shape = (
            self.batch_size,
            config.num_key_value_heads,
            self.max_seq_len,
            config.head_dim,
        )
        self.k = [
            torch.empty(shape, device=self.device, dtype=self.dtype)
            for _ in range(config.num_hidden_layers)
        ]
        self.v = [
            torch.empty(shape, device=self.device, dtype=self.dtype)
            for _ in range(config.num_hidden_layers)
        ]

    def write(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append T new tokens at the current offset; return the full history.

        Does NOT advance `length` -- that happens once per forward, in
        `advance()`.  Advancing here would make layer 1 write at offset T.
        """
        start = self.length
        n = k.shape[2]
        end = start + n
        if end > self.max_seq_len:
            raise RuntimeError(
                f"KV cache overflow: {end} > {self.max_seq_len}. "
                "Grow max_seq_len or reset the cache."
            )
        self.k[layer_idx][:, :, start:end] = k
        self.v[layer_idx][:, :, start:end] = v
        return self.k[layer_idx][:, :, :end], self.v[layer_idx][:, :, :end]

    def advance(self, n: int) -> None:
        self.length += n

    def reset(self) -> None:
        self.length = 0

    @property
    def memory_bytes(self) -> int:
        per = self.k[0].numel() * self.k[0].element_size()
        return 2 * len(self.k) * per

    def __repr__(self) -> str:
        return (
            f"KVCache(len={self.length}/{self.max_seq_len}, batch={self.batch_size}, "
            f"{self.memory_bytes / 1024**2:.0f} MiB)"
        )
