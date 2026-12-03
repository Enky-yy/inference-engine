"""Element-by-element validation of each primitive against HuggingFace.

These run without the downloaded model, so they are the fast feedback loop.
"""

import pytest
import torch
from types import SimpleNamespace

from engine.ops import (
    apply_rope,
    batched_causal_mask,
    causal_mask,
    gqa_attention,
    repeat_kv,
    rms_norm,
    rope_cos_sin,
    rotate_half,
    swiglu,
)

from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv as hf_repeat_kv,
)

torch.manual_seed(0)


# ---------------------------------------------------------------- RMSNorm


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_norm_matches_hf(dtype):
    hidden = 1024
    x = torch.randn(2, 5, hidden, dtype=dtype)
    w = torch.randn(hidden, dtype=dtype)

    ref_mod = Qwen3RMSNorm(hidden, eps=1e-6).to(dtype)
    with torch.no_grad():
        ref_mod.weight.copy_(w)
    ref = ref_mod(x)
    ours = rms_norm(x, w, eps=1e-6)

    assert torch.allclose(ours, ref, atol=1e-6, rtol=1e-5), (
        (ours - ref).abs().max().item()
    )


def test_rms_norm_is_scale_invariant():
    """The defining property: scaling the input must not change the output."""
    x = torch.randn(3, 64)
    w = torch.ones(64)
    a = rms_norm(x, w)
    b = rms_norm(x * 1000, w)
    assert torch.allclose(a, b, atol=1e-5)


# ------------------------------------------------------------------ RoPE


ROPE_THETA = 1_000_000.0


@pytest.fixture
def rope_cfg():
    # transformers 5.x keeps RoPE settings in `rope_parameters`
    return Qwen3Config(
        hidden_size=1024,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=3072,
        num_hidden_layers=2,
        vocab_size=1000,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
    )


def test_rope_tables_match_hf(rope_cfg):
    T = 37
    pos = torch.arange(T).unsqueeze(0)
    dummy = torch.zeros(1, 1, 128)

    ref_mod = Qwen3RotaryEmbedding(rope_cfg)
    with torch.no_grad():
        ref_cos, ref_sin = ref_mod(dummy, pos)

    cos, sin = rope_cos_sin(pos, 128, ROPE_THETA)
    assert torch.allclose(cos, ref_cos, atol=1e-6), (cos - ref_cos).abs().max()
    assert torch.allclose(sin, ref_sin, atol=1e-6), (sin - ref_sin).abs().max()


def test_rope_encodes_relative_position(rope_cfg):
    """<R(m)q, R(n)k> must depend only on m-n, for any offset."""
    D = 128
    q = torch.randn(1, 1, 1, D)
    k = torch.randn(1, 1, 1, D)

    def score(m, n):
        cos, sin = rope_cos_sin(torch.tensor([[m, n]]), D, ROPE_THETA)
        qr = apply_rope(q, cos[:, :1], sin[:, :1])
        kr = apply_rope(k, cos[:, 1:], sin[:, 1:])
        return (qr * kr).sum().item()

    assert score(5, 3) == pytest.approx(score(105, 103), abs=1e-3)
    assert score(5, 3) != pytest.approx(score(5, 4), abs=1e-3)


def test_apply_rope_matches_hf(rope_cfg):
    B, H, T, D = 2, 16, 11, 128
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    pos = torch.arange(T).unsqueeze(0)

    ref_mod = Qwen3RotaryEmbedding(rope_cfg)
    with torch.no_grad():
        cos, sin = ref_mod(torch.zeros(1, 1, D), pos)
    ref_q, ref_k = apply_rotary_pos_emb(q, k, cos, sin)

    ours_q = apply_rope(q, cos, sin)
    ours_k = apply_rope(k, cos, sin)
    assert torch.allclose(ours_q, ref_q, atol=1e-5)
    assert torch.allclose(ours_k, ref_k, atol=1e-5)


def test_rotate_half_preserves_norm():
    x = torch.randn(4, 8)
    assert torch.allclose(rotate_half(x).norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    # rotating twice is a 180-degree turn
    assert torch.allclose(rotate_half(rotate_half(x)), -x)


# ------------------------------------------------------------- attention


def test_repeat_kv_matches_hf():
    x = torch.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5).float()
    assert torch.equal(repeat_kv(x, 2), hf_repeat_kv(x, 2))


def test_repeat_kv_is_interleaved_not_tiled():
    x = torch.zeros(1, 2, 1, 1)
    x[0, 0] = 10
    x[0, 1] = 20
    out = repeat_kv(x, 2).flatten()
    assert out.tolist() == [10, 10, 20, 20]


def test_gqa_attention_matches_hf():
    B, Hq, Hkv, T, D = 2, 8, 2, 9, 16
    q = torch.randn(B, Hq, T, D)
    k = torch.randn(B, Hkv, T, D)
    v = torch.randn(B, Hkv, T, D)
    mask = causal_mask(T, torch.float32, torch.device("cpu"))

    module = SimpleNamespace(num_key_value_groups=Hq // Hkv, training=False)
    ref, _ = eager_attention_forward(
        module, q, k, v, mask, dropout=0.0, scaling=D**-0.5
    )
    ours = gqa_attention(q, k, v, mask, scale=D**-0.5)
    assert torch.allclose(ours, ref, atol=1e-5), (ours - ref).abs().max()


def test_causal_mask_blocks_the_future():
    mask = causal_mask(4, torch.float32, torch.device("cpu"))
    for i in range(4):
        assert torch.all(mask[i, : i + 1] == 0)   # self and past are visible
        assert torch.all(mask[i, i + 1 :] < 0)    # future is blocked


def test_causal_mask_with_offset_sees_every_cached_token():
    """A one-token decode after a 5-token prefill needs no masking at all."""
    mask = causal_mask(1, torch.float32, torch.device("cpu"), start=5)
    assert mask.shape == (1, 6)
    assert torch.all(mask == 0)


def test_causal_mask_with_offset_is_a_trapezoid():
    start, t = 4, 3
    mask = causal_mask(t, torch.float32, torch.device("cpu"), start=start)

    assert mask.shape == (t, start + t)
    for r in range(t):
        # row r is absolute position start+r: it sees columns 0..start+r
        assert torch.all(mask[r, : start + r + 1] == 0)
        assert torch.all(mask[r, start + r + 1 :] < 0)


# ------------------------------------------------------- batched causal mask


def test_batched_mask_matches_causal_mask_for_one_row():
    """B=1 must be byte-identical to the single-sequence mask."""
    starts = torch.tensor([7])
    got = batched_causal_mask(starts, 4, torch.float32, torch.device("cpu"))
    ref = causal_mask(4, torch.float32, torch.device("cpu"), start=7)

    assert got.shape == (1, 1, 4, 11)
    assert torch.equal(got[0, 0], ref)


def test_batched_mask_matches_causal_mask_with_zero_start():
    starts = torch.tensor([0])
    got = batched_causal_mask(starts, 5, torch.float32, torch.device("cpu"))
    ref = causal_mask(5, torch.float32, torch.device("cpu"))

    assert torch.equal(got[0, 0], ref)


def test_batched_mask_uses_each_rows_start():
    starts = torch.tensor([0, 3])
    mask = batched_causal_mask(starts, 2, torch.float32, torch.device("cpu"))
    allowed = mask[:, 0] == 0  # 0 = visible, finfo.min = masked

    assert mask.shape == (2, 1, 2, 5)
    assert allowed[0].tolist() == [
        [True, False, False, False, False],
        [True, True, False, False, False],
    ]
    assert allowed[1].tolist() == [
        [True, True, True, True, False],
        [True, True, True, True, True],
    ]


def test_batched_mask_accepts_a_host_total():
    """Passing `total` avoids a device sync and must not change the mask."""
    starts = torch.tensor([0, 3])
    computed = batched_causal_mask(starts, 2, torch.float32, torch.device("cpu"))
    explicit = batched_causal_mask(
        starts, 2, torch.float32, torch.device("cpu"), total=5
    )
    assert torch.equal(computed, explicit)


def test_batched_mask_never_blocks_an_entire_row():
    """Every row must keep at least its own position visible, or softmax is NaN."""
    starts = torch.tensor([0, 5, 11])
    mask = batched_causal_mask(starts, 3, torch.float32, torch.device("cpu"))

    for b in range(3):
        for i in range(3):
            assert (mask[b, 0, i] == 0).any()


def test_attention_with_cache_offset_matches_full_causal_attention():
    """Attending over [prefix + new chunk] == the last rows of a full pass."""
    B, H, D = 1, 2, 8
    P, T = 5, 3

    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, P + T, D)
    v = torch.randn(B, H, P + T, D)

    offset = gqa_attention(
        q, k, v, causal_mask(T, torch.float32, torch.device("cpu"), start=P)
    )

    # The prefix queries are irrelevant to the last rows, so any values do.
    q_full = torch.cat([torch.randn(B, H, P, D), q], dim=2)
    full = gqa_attention(
        q_full, k, v, causal_mask(P + T, torch.float32, torch.device("cpu"))
    )

    assert torch.allclose(offset, full[:, P:], atol=1e-6), (
        (offset - full[:, P:]).abs().max().item()
    )


def test_attention_is_causal():
    """Changing a future token must not change earlier outputs."""
    T, D = 6, 8
    q = torch.randn(1, 1, T, D)
    k = torch.randn(1, 1, T, D)
    v = torch.randn(1, 1, T, D)
    mask = causal_mask(T, torch.float32, torch.device("cpu"))

    a = gqa_attention(q, k, v, mask)
    v2 = v.clone()
    v2[:, :, -1] += 100.0
    b = gqa_attention(q, k, v2, mask)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
    assert not torch.allclose(a[:, -1], b[:, -1])


# ------------------------------------------------------------------ misc


def test_swiglu():
    gate = torch.randn(3, 5)
    up = torch.randn(3, 5)
    expected = torch.nn.functional.silu(gate) * up
    assert torch.allclose(swiglu(gate, up), expected)
