"""The transformer forward pass, assembled from our own ops.

Stage 2 deliberately has **no KV cache**.  Every call recomputes the whole
sequence, so generating token n costs O(n) attention work and O(n) recompute:
total O(n^2).  That is the baseline stage 3 destroys.

Everything here is validated against HuggingFace logits
(`tests/test_forward.py`), which is why the code stays boring and literal --
explicit layer loop, explicit reshapes, no clever fusion.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .loader import LayerWeights, ModelWeights
from .ops import apply_rope, causal_mask, gqa_attention, rms_norm, rope_cos_sin, swiglu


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
        hidden_states_out: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """input_ids: [B, T] int64 -> logits [B, T, vocab].

        `hidden_states_out`, when given, receives the residual stream after the
        embedding and after every layer.  It exists purely for debugging:
        comparing these against HF's per-layer outputs tells us exactly which
        layer diverges, instead of guessing from a wrong final logit.
        """
        cfg = self.config
        B, T = input_ids.shape
        device = input_ids.device

        if position_ids is None:
            position_ids = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
        elif position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)

        # 1. token embeddings.  [B,T,H]
        h = F.embedding(input_ids, self.weights.embed)
        if hidden_states_out is not None:
            hidden_states_out.append(h)

        # RoPE tables are computed once per forward, not once per layer:
        # every layer rotates with the same angles.
        cos, sin = rope_cos_sin(position_ids, cfg.head_dim, cfg.rope_theta, dtype=h.dtype)
        mask = causal_mask(T, h.dtype, device)

        # 2. the layer stack
        for i, layer in enumerate(self.weights.layers):
            h = self._attention_block(h, layer, cos, sin, mask)
            h = self._mlp_block(h, layer)
            if hidden_states_out is not None:
                hidden_states_out.append(h)

        # 3. final norm + unembedding (lm_head may be the tied embedding)
        h = rms_norm(h, self.weights.ln_final, cfg.rms_norm_eps)
        if hidden_states_out is not None:
            hidden_states_out.append(h)
        return F.linear(h, self.weights.lm_head)

    def __call__(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        hidden_states_out: list[torch.Tensor] | None = None,
    ):
        return self.forward(input_ids, position_ids, hidden_states_out)

    # ------------------------------------------------------------- internals

    def _attention_block(
        self,
        h: torch.Tensor,
        layer: LayerWeights,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """h = h + attn(rms_norm(h))  -- pre-norm residual."""
        cfg = self.config
        B, T, _ = h.shape

        n = rms_norm(h, layer.ln1, cfg.rms_norm_eps)

        # Projections.  q: Hq heads, k/v: Hkv heads -- GQA means wk/wv are
        # narrower than wq.  [B,T,H*D] -> [B,H,T,D]
        q = F.linear(n, layer.wq).view(B, T, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
        k = F.linear(n, layer.wk).view(B, T, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        v = F.linear(n, layer.wv).view(B, T, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)

        # Qwen3-only: per-head RMSNorm over head_dim, applied BEFORE RoPE.
        # Order matters; after-RoPE normalization produces plausible garbage.
        if layer.q_norm is not None:
            q = rms_norm(q, layer.q_norm, cfg.rms_norm_eps)
            k = rms_norm(k, layer.k_norm, cfg.rms_norm_eps)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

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
