"""Transformer primitives, written from scratch.

Every function here is validated element-by-element against HuggingFace's
reference implementation in `tests/test_ops.py`.  The four that matter:

    rms_norm          normalization (stage 2)
    rope_cos_sin      rotary position embedding tables
    apply_rope        the rotation itself
    gqa_attention     grouped-query attention with a causal mask

Design notes are inline: each `NOTE` marks a place where the obvious
implementation is subtly wrong.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "apply_rope",
    "batched_causal_mask",
    "causal_mask",
    "gqa_attention",
    "repeat_kv",
    "rms_norm",
    "rope_cos_sin",
    "rotate_half",
    "swiglu",
]


# ---------------------------------------------------------------------------
# normalization
# ---------------------------------------------------------------------------


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """y = x / sqrt(mean(x^2) + eps) * weight.

    NOTE 1: the reduction and the reciprocal square root run in fp32 even when
    the activations are bf16.  bf16 has 8 mantissa bits; averaging 1024 squares
    in bf16 loses ~3 decimal digits and shows up as ~1e-2 logit error.

    NOTE 2: the cast back to the input dtype happens *before* multiplying by
    the weight, matching HF's Qwen3RMSNorm.  Multiplying in fp32 and casting
    afterwards is slightly more accurate -- but then our logits would not match
    the reference bit-for-bit, and matching the oracle is the whole point of
    this stage.
    """
    input_dtype = x.dtype
    xf = x.to(torch.float32)
    variance = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(variance + eps)
    return weight * xf.to(input_dtype)


# ---------------------------------------------------------------------------
# rotary position embedding
# ---------------------------------------------------------------------------


def rope_cos_sin(
    positions: torch.Tensor,
    head_dim: int,
    theta: float,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute the cos/sin tables for a batch of positions.

    positions: [B, T] (or [T], promoted to [1, T])
    returns:   cos, sin of shape [B, T, head_dim]

    Each dimension pair gets its own angular frequency:

        inv_freq[i] = theta ** (-2i / head_dim)

    theta = 1e6 for Qwen3 (10k for original Llama): larger base = longer
    wavelengths = longer usable context before positions alias.
    """
    if positions.dim() == 1:
        positions = positions.unsqueeze(0)
    device = positions.device

    # fp32 throughout: cos/sin of large angles loses precision badly in bf16
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    freqs = torch.einsum("bt,d->btd", positions.to(torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)  # [B,T,D] -- each frequency twice
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """[x1, x2] -> [-x2, x1], the 90-degree rotation used by RoPE.

    NOTE: this is the half-split convention used by Llama/Qwen, where dimension
    i is paired with i + d/2.  The original RoPE paper interleaves adjacent
    dimensions instead.  The two are different permutations of the same idea --
    and checkpoints are trained with exactly one of them.
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x by its position.  x: [B, H, T, D]; cos/sin: [B, T, D].

    Because rotation is linear, (x*cos + rotate_half(x)*sin) is exactly the
    2x2 rotation applied to every (i, i+d/2) pair at once.
    """
    cos = cos.unsqueeze(1)  # [B,1,T,D] -> broadcast over heads
    sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


# ---------------------------------------------------------------------------
# attention
# ---------------------------------------------------------------------------


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand [B, Hkv, T, D] -> [B, Hkv*n_rep, T, D].

    NOTE: the expansion is *interleaved* -- kv head 0 becomes query heads
    0 and 1, kv head 1 becomes 2 and 3, ...  `torch.repeat` gives
    [kv0, kv1, kv0, kv1] instead and silently scrambles the heads.
    """
    if n_rep == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def causal_mask(
    t: int, dtype: torch.dtype, device: torch.device, start: int = 0
) -> torch.Tensor:
    """[T, start+T] additive mask.

    Row r (a new token at absolute position start+r) may attend to column c
    iff c <= start + r.

      start=0, t=512  -> classic lower triangle
      start=500, t=1  -> one row, everything visible (no mask effect)
      start=500, t=30 -> a trapezoid
    """

    total = start + t
    cols = torch.arange(total, device=device)
    rows = torch.arange(start, total, device=device)
    allowed = cols[None, :] <= rows[:, None]

    mask = torch.zeros(t, total, dtype=dtype, device=device)
    return mask.masked_fill(~allowed, torch.finfo(dtype).min)


def batched_causal_mask(
    starts: torch.Tensor,
    t: int,
    dtype: torch.dtype,
    device: torch.device,
    total: int | None = None,
) -> torch.Tensor:
    """[B, 1, T, total] additive mask for per-row absolute start positions.

    Row b's local token i sits at absolute position starts[b] + i and may
    attend to every cached column c <= starts[b] + i.

    `total` is the number of cached columns.  Pass it from the caller when the
    maximum start is already known on the host: computing `int(starts.max())`
    would force a device sync on every forward.

    The extra dim-1 axis broadcasts over query heads, so this plugs straight
    into gqa_attention's [B, Hq, T, total] scores.
    """
    if total is None:
        total = int(starts.max().item()) + t
    pos = starts[:, None] + torch.arange(t, device=device)  # [B, T]
    cols = torch.arange(total, device=device)  # [total]
    allowed = cols[None, None, :] <= pos[:, :, None]  # [B, T, total]

    mask = torch.zeros(len(starts), 1, t, total, dtype=dtype, device=device)
    return mask.masked_fill(~allowed[:, None], torch.finfo(dtype).min)


def gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention with grouped KV heads.

    q: [B, Hq, T, D]   k, v: [B, Hkv, T, D]   mask: [T, T] or broadcastable
    returns [B, T, Hq, D] -- heads already merged back into sequence-major
    """
    n_rep = q.shape[1] // k.shape[1]
    k = repeat_kv(k, n_rep)
    v = repeat_kv(v, n_rep)

    scale = scale if scale is not None else q.shape[-1] ** -0.5
    scores = torch.matmul(q, k.transpose(2, 3)) * scale
    if mask is not None:
        scores = scores + mask

    # NOTE: softmax in fp32.  In bf16 the exponentials of scores around 20+
    # lose too much precision and attention starts picking the wrong tokens.
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(probs, v)
    return out.transpose(1, 2).contiguous()


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """SwiGLU: silu(gate) * up.  One multiply instead of a bias+gelu."""
    return F.silu(gate) * up
