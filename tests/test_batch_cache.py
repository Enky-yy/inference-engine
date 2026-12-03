"""BatchKVCache invariants -- slot indirection, per-row offsets, compaction.

The contract `Model.forward` depends on:

  * `rows` selects which slots a forward touches; nothing else is read/written
  * `write()` appends at each row's own `lengths` but does NOT move them
  * `write()` returns the selected rows' history, up to max(start) + T
  * `advance()` moves only the selected rows, once per forward
  * multi-token writes require equal starts (prefill one row at a time otherwise)
  * `select()` compacts slots and their lengths together
  * overflow is per-row and loud, never silent
"""

from __future__ import annotations

import pytest
import torch

from engine.cache import BatchKVCache
from engine.config import ModelConfig

# Same shape as the real checkpoint, so the layout assumptions are exercised
# with the numbers we actually ship (28 layers, 8 KV heads, head_dim 128).
CFG = ModelConfig.from_dict(
    {
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": True,
        "dtype": "bfloat16",
    }
)

H = CFG.num_key_value_heads
D = CFG.head_dim
L = CFG.num_hidden_layers

torch.manual_seed(0)


def make_cache(**kwargs) -> BatchKVCache:
    kwargs.setdefault("max_batch_size", 4)
    kwargs.setdefault("max_seq_len", 16)
    kwargs.setdefault("dtype", torch.float32)
    return BatchKVCache(CFG, **kwargs)


def kv(rows: int, n: int) -> torch.Tensor:
    return torch.randn(rows, H, n, D)


def fill(c: BatchKVCache, slot: int, n: int) -> torch.Tensor:
    """Prefill `n` tokens into one slot and advance it."""
    c.set_rows([slot])
    k = kv(1, n)
    c.write(0, k, k)
    c.advance(n)
    return k


# ---------------------------------------------------------------- basics


def test_initial_state():
    c = make_cache(max_seq_len=32)

    assert c.num_slots == 0
    assert c.max_batch_size == 4
    assert c.rows.numel() == 0
    assert c.batch_size == 0
    assert c.lengths.tolist() == [0, 0, 0, 0]
    assert c.k[0].shape == (4, H, 32, D)
    assert c.v[0].shape == (4, H, 32, D)
    assert c.k[0].dtype == torch.float32
    assert len(c.k) == len(c.v) == L


def test_add_slot_returns_contiguous_slots():
    c = make_cache()
    assert [c.add_slot() for _ in range(3)] == [0, 1, 2]
    assert c.num_slots == 3


def test_add_slot_overflow_is_loud():
    c = make_cache(max_batch_size=1)
    c.add_slot()
    with pytest.raises(RuntimeError, match="no free slot"):
        c.add_slot()


def test_set_rows_rejects_inactive_slots():
    c = make_cache()
    c.add_slot()
    with pytest.raises(IndexError):
        c.set_rows([1])


def test_set_rows_stores_a_long_tensor():
    c = make_cache()
    c.add_slot()
    c.add_slot()
    c.set_rows([1, 0])
    assert c.rows.dtype == torch.long
    assert c.rows.tolist() == [1, 0]


# ------------------------------------------------------------ slot isolation


def test_prefill_writes_only_the_selected_slot():
    c = make_cache()
    c.add_slot()
    c.add_slot()
    before = c.k[0][0].clone()

    c.set_rows([1])
    k = kv(1, 3)
    c.write(0, k, k)

    assert torch.equal(c.k[0][1, :, :3], k[0])
    assert torch.equal(c.k[0][0], before), "slot 0 must be untouched"


def test_decode_writes_at_per_row_offsets():
    c = make_cache()
    c.add_slot()
    c.add_slot()
    fill(c, 0, 3)
    fill(c, 1, 5)

    c.set_rows([0, 1])
    k, v = kv(2, 1), kv(2, 1)
    c.write(0, k, v)

    assert torch.equal(c.k[0][0, :, 3:4], k[0])
    assert torch.equal(c.k[0][1, :, 5:6], k[1])
    assert torch.equal(c.v[0][0, :, 3:4], v[0])
    assert torch.equal(c.v[0][1, :, 5:6], v[1])


def test_decode_does_not_touch_the_other_rows_position():
    """The bug this catches: writing every row at lengths[0]."""
    c = make_cache()
    c.add_slot()
    c.add_slot()
    fill(c, 0, 3)
    fill(c, 1, 5)
    before = c.k[0][0, :, 3:4].clone()

    c.set_rows([1])
    k = kv(1, 1)
    c.write(0, k, k)

    assert torch.equal(c.k[0][0, :, 3:4], before)
    assert torch.equal(c.k[0][1, :, 5:6], k[0])


def test_advance_moves_only_selected_rows():
    c = make_cache()
    c.add_slot()
    c.add_slot()
    c.set_rows([1])
    c.advance(4)
    assert c.lengths[:2].tolist() == [0, 4]


def test_write_returns_per_row_history():
    c = make_cache()
    c.add_slot()
    c.add_slot()
    fill(c, 0, 3)
    fill(c, 1, 5)

    c.set_rows([0, 1])
    k, v = kv(2, 1), kv(2, 1)
    hk, hv = c.write(0, k, v)

    # max(start) + 1 = 6 columns, selected rows only.
    assert hk.shape == (2, H, 6, D)
    assert hv.shape == (2, H, 6, D)
    assert torch.equal(hk[0, :, 3:4], k[0])
    assert torch.equal(hk[1, :, 5:6], k[1])


def test_write_requires_selected_rows():
    c = make_cache()
    c.add_slot()
    with pytest.raises(RuntimeError, match="no rows selected"):
        c.write(0, kv(1, 1), kv(1, 1))


def test_write_rejects_a_batch_mismatch():
    c = make_cache()
    c.add_slot()
    c.set_rows([0])
    with pytest.raises(ValueError, match="does not match"):
        c.write(0, kv(2, 1), kv(2, 1))


def test_starts_and_max_start_track_lengths():
    c = make_cache()
    c.add_slot()
    c.add_slot()
    fill(c, 0, 3)
    fill(c, 1, 5)

    c.set_rows([0, 1])
    assert c.starts.tolist() == [3, 5]
    assert c.max_start == 5


def test_decode_write_does_not_sync(monkeypatch):
    """A .item() here would sync once per layer, ~28 times per forward."""
    c = make_cache()
    c.add_slot()
    c.set_rows([0])

    calls = []
    original = torch.Tensor.item
    monkeypatch.setattr(
        torch.Tensor, "item", lambda self: calls.append(1) or original(self)
    )
    c.write(0, kv(1, 1), kv(1, 1))

    assert calls == []


def test_group_prefill_requires_equal_starts():
    c = make_cache()
    c.add_slot()
    c.add_slot()
    fill(c, 0, 2)  # slot 0 at 2, slot 1 still at 0

    c.set_rows([0, 1])
    with pytest.raises(ValueError, match="equal starts"):
        c.write(0, kv(2, 2), kv(2, 2))


def test_group_prefill_writes_all_rows_at_once():
    c = make_cache()
    c.add_slot()
    c.add_slot()
    c.set_rows([0, 1])
    k = kv(2, 4)
    c.write(0, k, k)
    assert torch.equal(c.k[0][0, :, :4], k[0])
    assert torch.equal(c.k[0][1, :, :4], k[1])


def test_overflow_is_per_row_and_loud():
    c = make_cache(max_seq_len=4)
    c.add_slot()
    fill(c, 0, 4)

    c.set_rows([0])
    with pytest.raises(RuntimeError, match="overflow"):
        c.write(0, kv(1, 1), kv(1, 1))


# --------------------------------------------------------------- compaction


def test_select_compacts_k_v_and_lengths():
    c = make_cache()
    for _ in range(3):
        c.add_slot()
    a = fill(c, 0, 2)
    fill(c, 1, 3)
    b = fill(c, 2, 4)

    c.select([0, 2])

    assert c.num_slots == 2
    assert c.lengths[:2].tolist() == [2, 4]
    assert torch.equal(c.k[0][0, :, :2], a[0])
    assert torch.equal(c.k[0][1, :, :4], b[0])
    assert c.rows.tolist() == [0, 1]


def test_select_empty_empties_the_cache():
    c = make_cache()
    c.add_slot()
    fill(c, 0, 3)
    c.select([])
    assert c.num_slots == 0
    assert c.rows.numel() == 0


def test_select_rejects_inactive_slots():
    c = make_cache()
    c.add_slot()
    with pytest.raises(IndexError):
        c.select([1])


def test_select_preserves_the_order_it_is_given():
    c = make_cache()
    for _ in range(3):
        c.add_slot()
    a = fill(c, 0, 1)
    b = fill(c, 1, 2)

    c.select([1, 0])

    assert c.lengths[:2].tolist() == [2, 1]
    assert torch.equal(c.k[0][0, :, :2], b[0])
    assert torch.equal(c.k[0][1, :, :1], a[0])


# ------------------------------------------------------------------- reset


def test_reset_allows_reuse():
    c = make_cache()
    c.add_slot()
    fill(c, 0, 5)
    c.reset()
    assert c.num_slots == 0
    assert c.lengths.tolist() == [0, 0, 0, 0]
    assert c.add_slot() == 0


def test_memory_bytes_matches_the_formula():
    c = make_cache(max_batch_size=2, max_seq_len=16)
    # The buffers are float32, not the config's bf16.
    per_slot = CFG.kv_bytes_per_token("float32") * 16
    assert c.memory_bytes == 2 * per_slot


def test_repr_is_informative():
    c = make_cache()
    c.add_slot()
    c.set_rows([0])
    text = repr(c)
    assert "slots=1/4" in text
    assert "rows=[0]" in text
