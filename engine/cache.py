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


class BatchKVCache:
    """KV cache for a pool of sequences, addressed by slot.

    Layout per slot is unchanged: [max_batch, n_kv_heads, max_seq_len, head_dim].
    What is new is indirection: `rows` selects the slots the current forward
    touches, and `lengths` tracks how full each slot is.  A forward therefore
    writes into exactly the slots it was given and leaves every other
    sequence untouched.
    """

    def __init__(
        self,
        config: ModelConfig,
        max_batch_size: int = 4,
        max_seq_len: int = 2048,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ):
        if max_batch_size < 1:
            raise ValueError("max batch size must be greater or equal to 1")
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be >= 1")

        self.config = config
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.device = torch.device(device=device)
        self.dtype = dtype

        self.num_slots = 0
        # `lengths` is the GPU mirror; `_lengths` is the host copy that the hot
        # path uses so it never calls .item() (which would sync every layer).
        self.lengths = torch.zeros(
            self.max_batch_size, dtype=torch.long, device=self.device
        )
        self._lengths = [0] * self.max_batch_size
        self._row_list: list[int] = []
        self.rows = torch.empty(0, dtype=torch.long, device=self.device)
        self._starts = torch.empty(0, dtype=torch.long, device=self.device)

        shape = (
            self.max_batch_size,
            self.config.num_key_value_heads,
            self.max_seq_len,
            self.config.head_dim,
        )

        self.k = [
            torch.zeros(shape, dtype=self.dtype, device=self.device)
            for _ in range(self.config.num_hidden_layers)
        ]
        self.v = [
            torch.zeros(shape, dtype=self.dtype, device=self.device)
            for _ in range(self.config.num_hidden_layers)
        ]

    @property
    def batch_size(self) -> int:
        """Rows in the current forward -- NOT num_slots."""
        return self.rows.numel()

    @property
    def starts(self) -> torch.Tensor:
        """[R] first absolute position of each selected row."""
        return self._starts

    @property
    def max_start(self) -> int:
        """Largest start among the selected rows, as a Python int (no sync)."""
        return max((self._lengths[r] for r in self._row_list), default=0)

    def add_slot(self) -> int:
        if self.num_slots >= self.max_batch_size:
            raise RuntimeError(
                f"no free slot: {self.num_slots}/{self.max_batch_size} in use"
            )

        slot = self.num_slots
        self.lengths[slot] = 0
        self._lengths[slot] = 0
        self.num_slots += 1
        return slot

    def set_rows(self, rows) -> None:
        if isinstance(rows, torch.Tensor):
            row_list = [int(r) for r in rows.tolist()]
        else:
            row_list = [int(r) for r in rows]

        if row_list:
            if min(row_list) < 0 or max(row_list) >= self.num_slots:
                raise IndexError(
                    f"row index out of range for {self.num_slots} active slots"
                )

        self._row_list = row_list
        self.rows = torch.tensor(row_list, dtype=torch.long, device=self.device)
        self._starts = torch.tensor(
            [self._lengths[r] for r in row_list],
            dtype=torch.long,
            device=self.device,
        )

    def write(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append T tokens for the selected rows; return their history.

        Does NOT advance lengths -- that happens once per forward, in
        advance(), after every layer has written.
        """

        rows = self.rows
        if rows.numel() == 0:
            raise RuntimeError("no rows selected; call set_rows() first")
        if rows.numel() != k.shape[0]:
            raise ValueError("k/v batch does not match the selected rows")

        starts = self._starts
        n = k.shape[2]
        end = self.max_start + n
        if end > self.max_seq_len:
            raise RuntimeError(
                f"KV cache overflow: {end} > {self.max_seq_len}. "
                "Grow max_seq_len or finish the sequence."
            )

        if n == 1:
            self.k[layer_idx][rows, :, starts] = k[:, :, 0]
            self.v[layer_idx][rows, :, starts] = v[:, :, 0]
        else:
            # Prefill: a uniform slice is only valid when all rows agree on
            # the start.  New slots all start at 0, so this is the common case.
            row_starts = {self._lengths[r] for r in self._row_list}
            if len(row_starts) != 1:
                raise ValueError(
                    "multi-token write needs equal starts per row; "
                    "prefill rows one at a time when their lengths differ"
                )
            s = row_starts.pop()
            self.k[layer_idx][rows, :, s : s + n] = k
            self.v[layer_idx][rows, :, s : s + n] = v
        return (
            self.k[layer_idx][rows, :, :end],
            self.v[layer_idx][rows, :, :end],
        )

    def advance(self, n: int) -> None:
        self.lengths[self.rows] += n
        for r in self._row_list:
            self._lengths[r] += n

    def select(self, keep) -> None:
        """Keep only the given slot indices, in order, and renumber 0..n-1.

        Only the used prefix of each slot is copied.  The full max_seq_len copy
        is exactly the waste the paged cache in stage 7 removes.
        """
        if isinstance(keep, torch.Tensor):
            keep_list = [int(k) for k in keep.tolist()]
        else:
            keep_list = [int(k) for k in keep]
        n = len(keep_list)
        if n == 0:
            self.num_slots = 0
            self._row_list = []
            self.rows = torch.empty(0, dtype=torch.long, device=self.device)
            self._starts = torch.empty(0, dtype=torch.long, device=self.device)
            return
        if max(keep_list) >= self.num_slots or min(keep_list) < 0:
            raise IndexError("cannot keep a slot that is not active")

        keep_t = torch.tensor(keep_list, dtype=torch.long, device=self.device)
        max_len = max(self._lengths[k] for k in keep_list)
        if max_len > 0:
            for i in range(len(self.k)):
                # RHS is advanced indexing -> a fresh copy, so overlap is safe.
                self.k[i][:n, :, :max_len] = self.k[i][keep_t, :, :max_len]
                self.v[i][:n, :, :max_len] = self.v[i][keep_t, :, :max_len]
        self.lengths[:n] = self.lengths[keep_t]
        self._lengths[:n] = [self._lengths[k] for k in keep_list]
        self.num_slots = n
        self._row_list = list(range(n))
        self.rows = torch.arange(n, device=self.device)
        self._starts = torch.tensor(
            self._lengths[:n], dtype=torch.long, device=self.device
        )

    def reset(self) -> None:
        self.num_slots = 0
        self.lengths.zero_()
        self._lengths = [0] * self.max_batch_size
        self._row_list = []
        self.rows = torch.empty(0, dtype=torch.long, device=self.device)
        self._starts = torch.empty(0, dtype=torch.long, device=self.device)

    @property
    def memory_bytes(self) -> int:
        per = self.k[0].numel() * self.k[0].element_size()
        return 2 * len(self.k) * per

    def __repr__(self) -> str:
        return (
            f"BatchKVCache(slots={self.num_slots}/{self.max_batch_size}, "
            f"rows={self.rows.tolist()}, max_seq={self.max_seq_len}, "
            f"{self.memory_bytes / 1024**2:.0f} MiB)"
        )
