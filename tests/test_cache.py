"""KV cache invariants -- no model, no GPU, runs in milliseconds.

These pin down the contract `Model.forward` depends on:

  * `write()` appends at the current offset but does NOT move `length`
  * `write()` returns the FULL history (cached + new), as a view
  * `advance()` moves `length` exactly once per forward
  * overflowing the preallocated capacity is a loud error, never silent
  * `memory_bytes` matches `config.kv_bytes_per_token()`
"""

from __future__ import annotations

import inspect

import pytest
import torch

from engine.cache import KVCache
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


def make_cache(**kwargs) -> KVCache:
    kwargs.setdefault("batch_size", 1)
    kwargs.setdefault("max_seq_len", 16)
    kwargs.setdefault("dtype", torch.float32)
    return KVCache(CFG, **kwargs)


def kv(n: int, batch: int = 1) -> torch.Tensor:
    return torch.randn(batch, H, n, D)


# ---------------------------------------------------------------- basics


def test_initial_state():
    c = make_cache(max_seq_len=32)

    assert c.length == 0
    assert c.batch_size == 1
    assert len(c.k) == len(c.v) == L
    # One buffer per layer, keyed by KV heads -- not query heads.
    assert c.k[0].shape == (1, H, 32, D)
    assert c.k[0].dtype == torch.float32
    assert c.v[0].shape == (1, H, 32, D)


def test_bad_batch_size_rejected():
    with pytest.raises(ValueError):
        make_cache(batch_size=0)


def test_default_capacity_can_hold_a_real_prompt():
    """A default of 1 would overflow on the very first prefill."""
    default = inspect.signature(KVCache.__init__).parameters[
        "max_seq_len"
    ].default
    assert default >= 512


# ------------------------------------------------------------ write/advance


def test_write_does_not_advance_length():
    c = make_cache()
    k, v = kv(3), kv(3)

    c.write(0, k, v)
    assert c.length == 0, "advance() is once per forward, not once per layer"

    c.advance(3)
    assert c.length == 3


def test_write_stores_at_current_offset():
    c = make_cache()
    k, v = kv(3), kv(3)

    c.write(0, k, v)
    c.advance(3)

    assert torch.equal(c.k[0][:, :, :3], k)
    assert torch.equal(c.v[0][:, :, :3], v)


def test_write_returns_the_full_history():
    c = make_cache()
    a, b = kv(3), kv(2)

    c.write(0, a, a)
    c.advance(3)

    k, v = c.write(0, b, b)  # append 2 tokens at offset 3

    assert k.shape == (1, H, 5, D)
    assert v.shape == (1, H, 5, D)
    assert torch.equal(k[:, :, :3], a)
    assert torch.equal(k[:, :, 3:], b)


def test_history_is_appended_not_overwritten():
    c = make_cache()
    a, b = kv(2), kv(2)

    c.write(0, a, a)
    c.advance(2)
    c.write(0, b, b)
    c.advance(2)

    assert c.length == 4
    assert torch.equal(c.k[0][:, :, :2], a)
    assert torch.equal(c.k[0][:, :, 2:4], b)


def test_each_layer_owns_its_own_buffers():
    c = make_cache()
    a, b = kv(2), kv(2)

    c.write(0, a, a)
    c.write(1, b, b)
    c.advance(2)

    assert torch.equal(c.k[0][:, :, :2], a)
    assert torch.equal(c.k[1][:, :, :2], b)
    assert not torch.equal(c.k[0][:, :, :2], c.k[1][:, :, :2])


def test_batch_rows_are_independent():
    c = make_cache(batch_size=2)
    k = torch.randn(2, H, 3, D)
    v = torch.randn(2, H, 3, D)

    c.write(0, k, v)
    c.advance(3)

    assert torch.equal(c.k[0][0, :, :3], k[0])
    assert torch.equal(c.k[0][1, :, :3], k[1])
    assert torch.equal(c.v[0][1, :, :3], v[1])


# ---------------------------------------------------------------- overflow


def test_overflow_raises():
    c = make_cache(max_seq_len=4)

    with pytest.raises(RuntimeError, match="overflow"):
        c.write(0, kv(5), kv(5))


def test_overflow_accounts_for_already_cached_tokens():
    c = make_cache(max_seq_len=4)
    c.write(0, kv(3), kv(3))
    c.advance(3)

    with pytest.raises(RuntimeError, match="overflow"):
        c.write(0, kv(2), kv(2))


def test_exact_fit_is_allowed():
    c = make_cache(max_seq_len=4)

    k, v = c.write(0, kv(4), kv(4))

    assert k.shape[-2] == 4
    assert v.shape[-2] == 4


# ------------------------------------------------------------ memory / repr


def test_memory_bytes_matches_the_config_formula():
    max_seq = 4096
    c = make_cache(max_seq_len=max_seq, dtype=torch.bfloat16)

    expected = CFG.kv_bytes_per_token("bfloat16") * max_seq
    assert c.memory_bytes == expected
    # spelled out: K and V * layers * kv heads * positions * head_dim * 2 bytes
    assert c.memory_bytes == 2 * L * H * max_seq * D * 2


def test_memory_bytes_scales_with_batch():
    a = make_cache(batch_size=1, max_seq_len=64, dtype=torch.bfloat16)
    b = make_cache(batch_size=3, max_seq_len=64, dtype=torch.bfloat16)

    assert b.memory_bytes == 3 * a.memory_bytes


def test_repr_reports_state_without_crashing():
    c = make_cache(max_seq_len=16)
    c.write(0, kv(3), kv(3))
    c.advance(3)

    text = repr(c)
    assert "KVCache" in text
    assert "3/16" in text
    assert "MiB" in text


# ------------------------------------------------------------------- reset


def test_reset_rewinds_and_allows_reuse():
    c = make_cache()
    c.write(0, kv(3), kv(3))
    c.advance(3)

    c.reset()
    assert c.length == 0

    b = kv(2)
    c.write(0, b, b)
    c.advance(2)

    assert c.length == 2
    assert torch.equal(c.k[0][:, :, :2], b)
