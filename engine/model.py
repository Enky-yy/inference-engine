"""The transformer forward pass, assembled from our own ops.

Stage 2 established correctness with a plain full forward.  Stage 3 adds an
optional, preallocated KV cache: with `cache=None` every call recomputes the
whole sequence (the O(n^2) baseline), with a cache every call processes only
the new tokens and reads the history out of `KVCache`.

Prefill and decode run the *same* code path -- only `T` and the cache offset
differ.  Everything here is validated against HuggingFace logits
(`tests/test_forward.py`, `tests/test_decode.py`), which is why the code stays
boring and literal: explicit layer loop, explicit reshapes, no clever fusion.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .cache import BatchKVCache, KVCache
from .loader import LayerWeights, ModelWeights
from .ops import (
    apply_rope,
    batched_causal_mask,
    causal_mask,
    gqa_attention,
    rms_norm,
    rope_cos_sin,
    swiglu,
)


class Model:
    """A decoder-only transformer over pre-loaded, plain tensors."""

    def __init__(self, weights: ModelWeights):
        self.weights = weights
        self.config = weights.config

    # ------------------------------------------------------------------ info

    @property
    def device(self) -> torch.device:
        return self.weights.device

    @property
    def dtype(self) -> torch.dtype:
        return self.weights.dtype

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Model({self.config.model_id}, {self.config})"

    # --------------------------------------------------------------- forward

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        cache: KVCache | BatchKVCache | None = None,
        hidden_states_out: list[torch.Tensor] | None = None,
        logits_to_keep: int | None = None,
    ) -> torch.Tensor:
        """input_ids: [B, T] int64 -> logits [B, T, vocab].

        `cache`, when given, is appended to and then advanced by T.  On the
        first call (prefill) it is empty; every later call passes the single
        new token and pays for one token, not the whole prefix.

        `hidden_states_out`, when given, receives the residual stream after the
        embedding and after every layer.  It exists purely for debugging:
        comparing these against HF's per-layer outputs tells us exactly which
        layer diverges, instead of guessing from a wrong final logit.
        """
        cfg = self.config
        B, T = input_ids.shape
        device = input_ids.device

        if cache is not None and cache.batch_size != B:
            raise ValueError("cache batch size does not match input batch size")

        batched = isinstance(cache, BatchKVCache)
        if batched:
            starts = cache.starts
        else:
            start = cache.length if cache is not None else 0

        if position_ids is None:
            if batched:
                position_ids = starts[:, None] + torch.arange(T, device=device)
            else:
                position_ids = torch.arange(start, start + T, device=device).unsqueeze(
                    0
                )  # [1, T]
        elif position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)

        # 1. token embeddings.  [B,T,H]
        h = F.embedding(input_ids, self.weights.embed)
        if hidden_states_out is not None:
            hidden_states_out.append(h)

        # RoPE tables are computed once per forward, not once per layer:
        # every layer rotates with the same angles.
        cos, sin = rope_cos_sin(
            position_ids, cfg.head_dim, cfg.rope_theta, dtype=h.dtype
        )
        if batched:
            mask = batched_causal_mask(
                starts, T, h.dtype, device, total=cache.max_start + T
            )
        else:
            mask = causal_mask(T, h.dtype, device, start=start)

        # 2. the layer stack
        for i, layer in enumerate(self.weights.layers):
            h = self._attention_block(h, layer, cos, sin, mask, cache, i)
            h = self._mlp_block(h, layer)
            if hidden_states_out is not None:
                hidden_states_out.append(h)

        # ---- 3. advance ONCE, after every layer has written ----------------
        if cache is not None:
            cache.advance(T)

        # 4. final norm + unembedding (lm_head may be the tied embedding)
        h = rms_norm(h, self.weights.ln_final, cfg.rms_norm_eps)
        if hidden_states_out is not None:
            hidden_states_out.append(h)
        if logits_to_keep is not None:
            if not 1 <= logits_to_keep <= T:
                raise ValueError(
                    f"logits_to_keep must be in [1, {T}], got {logits_to_keep}"
                )
            h = h[:, -logits_to_keep:, :]
        return F.linear(h, self.weights.lm_head)

    def __call__(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        cache: KVCache | BatchKVCache | None = None,
        hidden_states_out: list[torch.Tensor] | None = None,
        logits_to_keep: int | None = None,
    ):
        return self.forward(
            input_ids, position_ids, cache, hidden_states_out, logits_to_keep
        )

    # ------------------------------------------------------------- internals

    def _attention_block(
        self,
        h: torch.Tensor,
        layer: LayerWeights,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        cache: KVCache | None,
        layer_idx: int,
    ) -> torch.Tensor:
        """h = h + attn(rms_norm(h))  -- pre-norm residual."""
        cfg = self.config
        B, T, _ = h.shape

        n = rms_norm(h, layer.ln1, cfg.rms_norm_eps)

        # Projections.  q: Hq heads, k/v: Hkv heads -- GQA means wk/wv are
        # narrower than wq.  [B,T,H*D] -> [B,H,T,D]
        q = (
            F.linear(n, layer.wq)
            .view(B, T, cfg.num_attention_heads, cfg.head_dim)
            .transpose(1, 2)
        )
        k = (
            F.linear(n, layer.wk)
            .view(B, T, cfg.num_key_value_heads, cfg.head_dim)
            .transpose(1, 2)
        )
        v = (
            F.linear(n, layer.wv)
            .view(B, T, cfg.num_key_value_heads, cfg.head_dim)
            .transpose(1, 2)
        )

        # Qwen3-only: per-head RMSNorm over head_dim, applied BEFORE RoPE.
        # Order matters; after-RoPE normalization produces plausible garbage.
        if layer.q_norm is not None:
            q = rms_norm(q, layer.q_norm, cfg.rms_norm_eps)
            k = rms_norm(k, layer.k_norm, cfg.rms_norm_eps)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if cache is not None:
            k, v = cache.write(layer_idx, k, v)  # [B, Hkv, start+T, D]

        o = gqa_attention(q, k, v, mask)  # [B,T,Hq,D]
        o = F.linear(o.reshape(B, T, cfg.q_proj_dim), layer.wo)
        return h + o

    def _mlp_block(self, h: torch.Tensor, layer: LayerWeights) -> torch.Tensor:
        """h = h + down(swiglu(norm(h)))."""
        cfg = self.config
        n = rms_norm(h, layer.ln2, cfg.rms_norm_eps)
        # NOTE (optimization for later): gate_proj and up_proj share the same
        # input, so real engines concatenate the weights and run one GEMM.
        gate = F.linear(n, layer.w_gate)
        up = F.linear(n, layer.w_up)
        return h + F.linear(swiglu(gate, up), layer.w_down)
