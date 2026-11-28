"""Model configuration.

Why this file exists
--------------------
Every other module (loader, model, cache, scheduler) needs the same handful of
numbers: how many layers, how wide, how many KV heads, what rope theta, is the
lm_head tied to the embedding.  Parsing them once into an immutable dataclass
means one code path serves Qwen3, Llama, and friends, and means a typo in a
shape shows up in one place instead of ten.

Two fields deserve attention because they are the #1 source of silent bugs when
re-implementing a transformer:

  head_dim
      It is NOT always hidden_size / num_attention_heads.  Qwen3-0.6B has
      hidden_size=1024 and 16 heads, which suggests 64 -- but its real head_dim
      is 128, so q_proj emits 16*128=2048 features.  We always prefer the
      explicit value from config.json and only fall back to the division.

  num_key_value_heads
      With GQA (grouped-query attention) k_proj/v_proj are smaller than
      q_proj: 8 KV heads shared by 16 query heads.  Getting this wrong still
      "runs" -- it just produces garbage logits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# bytes per element, keyed by the strings that appear in config.json
DTYPE_BYTES: dict[str, int] = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "float64": 8,
    "int8": 1,
}


def _get(d: dict, *names, default=None):
    """First present key wins.  Configs have drifted over the years
    (torch_dtype -> dtype, head_dim sometimes missing, ...)."""
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return default


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    dtype: str
    has_qk_norm: bool

    # ---------------------------------------------------------------- derived

    @property
    def num_key_value_groups(self) -> int:
        """How many query heads share one KV head."""
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def q_proj_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_proj_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def element_size(self) -> int:
        return DTYPE_BYTES[self.dtype]

    def kv_bytes_per_token(self, dtype: str | None = None) -> int:
        """KV cache cost of ONE token, summed over all layers.

        K and V, each [n_kv_heads, head_dim] per layer.
        """
        es = DTYPE_BYTES[dtype or self.dtype]
        return 2 * self.num_hidden_layers * self.num_key_value_heads * self.head_dim * es

    def param_count(self) -> int:
        """Analytic parameter count.  Compared against the real checkpoint in
        scripts/inspect_model.py -- if they disagree, our mental model is wrong."""
        h = self.hidden_size
        n = self.num_hidden_layers
        per_layer = (
            self.q_proj_dim * h          # q_proj
            + self.kv_proj_dim * h       # k_proj
            + self.kv_proj_dim * h       # v_proj
            + h * self.q_proj_dim        # o_proj
            + self.intermediate_size * h  # gate_proj
            + self.intermediate_size * h  # up_proj
            + h * self.intermediate_size  # down_proj
            + 2 * h                      # two RMSNorms
        )
        if self.has_qk_norm:
            per_layer += 2 * self.head_dim  # q_norm, k_norm
        total = n * per_layer + h + self.vocab_size * h  # final norm + embed
        if not self.tie_word_embeddings:
            total += self.vocab_size * h  # lm_head
        return total

    def weight_bytes(self) -> int:
        return self.param_count() * self.element_size

    # -------------------------------------------------------------- factories

    @classmethod
    def from_dict(cls, cfg: dict, model_id: str = "<memory>") -> "ModelConfig":
        hidden = cfg["hidden_size"]
        heads = cfg["num_attention_heads"]
        # explicit head_dim wins; fall back to the classic division
        head_dim = _get(cfg, "head_dim", default=hidden // heads)

        return cls(
            model_id=model_id,
            hidden_size=hidden,
            num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=heads,
            num_key_value_heads=_get(cfg, "num_key_value_heads", default=heads),
            head_dim=head_dim,
            intermediate_size=cfg["intermediate_size"],
            vocab_size=cfg["vocab_size"],
            max_position_embeddings=_get(
                cfg, "max_position_embeddings", "max_seq_len", default=4096
            ),
            rms_norm_eps=_get(cfg, "rms_norm_eps", "layer_norm_eps", default=1e-6),
            rope_theta=_get(cfg, "rope_theta", default=10_000.0),
            tie_word_embeddings=bool(_get(cfg, "tie_word_embeddings", default=False)),
            dtype=str(_get(cfg, "dtype", "torch_dtype", default="bfloat16")),
            has_qk_norm=bool(
                _get(cfg, "has_qk_norm", default=False)
                or cfg.get("architectures", [""])[0].startswith("Qwen3")
            ),
        )

    @classmethod
    def from_pretrained(cls, path: str | Path) -> "ModelConfig":
        path = Path(path)
        cfg_path = path / "config.json" if path.is_dir() else path
        cfg = json.loads(cfg_path.read_text())
        model_id = cfg_path.parent.name if cfg_path.name == "config.json" else str(path)
        return cls.from_dict(cfg, model_id=model_id)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"ModelConfig({self.model_id}: {self.num_hidden_layers}L x {self.hidden_size}d, "
            f"{self.num_attention_heads}q/{self.num_key_value_heads}kv heads, "
            f"head_dim={self.head_dim}, vocab={self.vocab_size}, {self.dtype})"
        )
