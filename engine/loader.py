"""Load HuggingFace safetensors into plain tensors.

Design choice
-------------
We do NOT instantiate HuggingFace's `Qwen3ForCausalLM`.  We pull the raw
tensors out of the checkpoint and hand them to our own model in `engine/model.py`.
Reasons:

  * It is the only way to actually learn what is inside a checkpoint.
  * It sidesteps the transformers-5.x modeling/cache API churn.
  * Later stages (quantization, custom kernels, paged cache) need direct
    control of the tensors anyway.

The checkpoint uses `model.layers.{i}.self_attn.q_proj.weight`-style names.
We map them to short, stable names (`wq`, `wk`, ...).  The mapping is explicit
and testable -- no reflection, no `setattr` magic.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open

from .config import ModelConfig

# --------------------------------------------------------------------------
# name mapping: HuggingFace -> ours
# --------------------------------------------------------------------------

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

_LAYER_KEYS: dict[str, str] = {
    "input_layernorm.weight": "ln1",
    "post_attention_layernorm.weight": "ln2",
    "self_attn.q_proj.weight": "wq",
    "self_attn.k_proj.weight": "wk",
    "self_attn.v_proj.weight": "wv",
    "self_attn.o_proj.weight": "wo",
    "self_attn.q_norm.weight": "q_norm",
    "self_attn.k_norm.weight": "k_norm",
    "mlp.gate_proj.weight": "w_gate",
    "mlp.up_proj.weight": "w_up",
    "mlp.down_proj.weight": "w_down",
}

_TOP_KEYS: dict[str, str] = {
    "model.embed_tokens.weight": "embed",
    "model.norm.weight": "ln_final",
    "lm_head.weight": "lm_head",
}

# Present in some checkpoints, irrelevant for inference.
_IGNORED_SUFFIXES = (
    "rotary_emb.inv_freq",
    "rotary_emb.cos_cached",
    "rotary_emb.sin_cached",
)


def _hf_to_local(name: str) -> str | None:
    """Map one checkpoint key to our key, or None if we should skip it."""
    if any(name.endswith(s) for s in _IGNORED_SUFFIXES):
        return None
    if name in _TOP_KEYS:
        return _TOP_KEYS[name]
    m = _LAYER_RE.match(name)
    if m:
        idx, rest = m.group(1), m.group(2)
        if rest in _LAYER_KEYS:
            return f"layers.{idx}.{_LAYER_KEYS[rest]}"
        if any(rest.endswith(s) for s in _IGNORED_SUFFIXES):
            return None
    return None


# --------------------------------------------------------------------------
# containers
# --------------------------------------------------------------------------


@dataclass
class LayerWeights:
    ln1: torch.Tensor
    wq: torch.Tensor
    wk: torch.Tensor
    wv: torch.Tensor
    wo: torch.Tensor
    ln2: torch.Tensor
    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor
    q_norm: torch.Tensor | None = None
    k_norm: torch.Tensor | None = None

    def named_tensors(self) -> list[tuple[str, torch.Tensor]]:
        out = [
            ("ln1", self.ln1),
            ("wq", self.wq),
            ("wk", self.wk),
            ("wv", self.wv),
            ("wo", self.wo),
            ("ln2", self.ln2),
            ("w_gate", self.w_gate),
            ("w_up", self.w_up),
            ("w_down", self.w_down),
        ]
        if self.q_norm is not None:
            out.append(("q_norm", self.q_norm))
        if self.k_norm is not None:
            out.append(("k_norm", self.k_norm))
        return out


@dataclass
class ModelWeights:
    config: ModelConfig
    embed: torch.Tensor
    layers: list[LayerWeights]
    ln_final: torch.Tensor
    lm_head: torch.Tensor
    device: torch.device
    dtype: torch.dtype
    disk_bytes: int = 0
    skipped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    # ---------------------------------------------------------------- helpers

    @property
    def nbytes(self) -> int:
        total = self.embed.numel() + self.ln_final.numel()
        if self.lm_head.data_ptr() != self.embed.data_ptr():  # not tied
            total += self.lm_head.numel()
        for layer in self.layers:
            total += sum(t.numel() for _, t in layer.named_tensors())
        return total * self.embed.element_size()

    @property
    def tied_embeddings(self) -> bool:
        return self.lm_head.data_ptr() == self.embed.data_ptr()

    def to(self, device: str | torch.device) -> "ModelWeights":
        dev = torch.device(device)
        self.embed = self.embed.to(dev)
        self.ln_final = self.ln_final.to(dev)
        self.lm_head = self.lm_head.to(dev)
        for layer in self.layers:
            for name, tensor in layer.named_tensors():
                setattr(layer, name, tensor.to(dev))
        self.device = dev
        return self

    def summary(self) -> list[tuple[str, tuple[int, ...], str, int]]:
        rows: list[tuple[str, tuple[int, ...], str, int]] = []

        def add(name: str, t: torch.Tensor) -> None:
            rows.append((name, tuple(t.shape), str(t.dtype).replace("torch.", ""), t.numel() * t.element_size()))

        add("embed", self.embed)
        for i, layer in enumerate(self.layers):
            for name, t in layer.named_tensors():
                add(f"layers.{i}.{name}", t)
        add("ln_final", self.ln_final)
        if not self.tied_embeddings:
            add("lm_head", self.lm_head)
        return rows


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def _shard_paths(model_dir: Path) -> list[Path]:
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        return sorted({model_dir / fname for fname in weight_map.values()})
    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]
    found = sorted(model_dir.glob("*.safetensors"))
    if not found:
        raise FileNotFoundError(
            f"No *.safetensors in {model_dir}. Run scripts/download_model.py first."
        )
    return found


def _resolve_dtype(cfg: ModelConfig, dtype: str | torch.dtype | None) -> torch.dtype:
    if dtype is None:
        dtype = cfg.dtype
    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if dtype not in mapping:
        raise ValueError(f"unsupported dtype {dtype!r}; choose from {sorted(mapping)}")
    return mapping[dtype]


def load_weights(
    path: str | Path,
    device: str | torch.device = "cpu",
    dtype: str | torch.dtype | None = None,
) -> ModelWeights:
    """Read a checkpoint directory into plain tensors on `device`.

    Tensors are cast and moved as they are read, so peak host memory stays near
    one shard rather than the whole model.  (Matters at 70B; a good habit now.)
    """
    model_dir = Path(path)
    if not model_dir.is_dir():
        raise NotADirectoryError(f"{model_dir} is not a directory")

    cfg = ModelConfig.from_pretrained(model_dir)
    torch_dtype = _resolve_dtype(cfg, dtype)
    dev = torch.device(device)

    shards = _shard_paths(model_dir)
    disk_bytes = sum(p.stat().st_size for p in shards)

    # target name -> tensor
    tensors: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for hf_name in f.keys():
                local = _hf_to_local(hf_name)
                if local is None:
                    skipped.append(hf_name)
                    continue
                t = f.get_tensor(hf_name)
                tensors[local] = t.to(device=dev, dtype=torch_dtype)

    # ---- assemble -------------------------------------------------------
    missing = []
    for key in ("embed", "ln_final"):
        if key not in tensors:
            missing.append(key)
    for i in range(cfg.num_hidden_layers):
        for key in ("ln1", "wq", "wk", "wv", "wo", "ln2", "w_gate", "w_up", "w_down"):
            if f"layers.{i}.{key}" not in tensors:
                missing.append(f"layers.{i}.{key}")
    if missing:
        raise KeyError(
            f"checkpoint is missing {len(missing)} expected tensors, e.g. {missing[:6]}. "
            f"Was this exported with a different naming scheme?"
        )

    layers = []
    for i in range(cfg.num_hidden_layers):
        get = lambda k: tensors.pop(f"layers.{i}.{k}")  # noqa: E731
        layers.append(
            LayerWeights(
                ln1=get("ln1"),
                wq=get("wq"),
                wk=get("wk"),
                wv=get("wv"),
                wo=get("wo"),
                ln2=get("ln2"),
                w_gate=get("w_gate"),
                w_up=get("w_up"),
                w_down=get("w_down"),
                q_norm=tensors.pop(f"layers.{i}.q_norm", None),
                k_norm=tensors.pop(f"layers.{i}.k_norm", None),
            )
        )

    embed = tensors.pop("embed")
    ln_final = tensors.pop("ln_final")
    lm_head = tensors.pop("lm_head", None)

    notes: list[str] = []
    if lm_head is None:
        if not cfg.tie_word_embeddings:
            raise KeyError(
                "checkpoint has no lm_head.weight but config says tie_word_embeddings=false"
            )
        lm_head = embed  # tied: same storage, zero extra memory
        notes.append("lm_head absent -> aliased to embed (tied embeddings)")
    elif cfg.tie_word_embeddings:
        # Several released checkpoints (Qwen3-0.6B among them) ship a redundant
        # copy of the embedding matrix as lm_head even though the config says
        # the weights are tied.  It is ~300 MB of pure waste if we keep both.
        if torch.equal(lm_head, embed):
            lm_head = embed
            notes.append(
                "checkpoint shipped a duplicate lm_head.weight; dropped it "
                f"({embed.numel() * embed.element_size() / 1024**2:.0f} MiB saved)"
            )
        else:
            notes.append(
                "config says tied but lm_head != embed; keeping both (weights win)"
            )

    weights = ModelWeights(
        config=cfg,
        embed=embed,
        layers=layers,
        ln_final=ln_final,
        lm_head=lm_head,
        device=dev,
        dtype=torch_dtype,
        disk_bytes=disk_bytes,
        skipped=skipped,
        notes=notes,
    )
    verify_shapes(weights)
    return weights


def verify_shapes(w: ModelWeights) -> None:
    """Cheap, explicit shape checks.  A wrong shape here is a wrong logit later,
    and a wrong logit is much harder to debug than a raised exception."""
    c = w.config
    h, qd, kvd, inter, vocab = (
        c.hidden_size,
        c.q_proj_dim,
        c.kv_proj_dim,
        c.intermediate_size,
        c.vocab_size,
    )

    def expect(name: str, t: torch.Tensor, shape: tuple[int, ...]) -> None:
        if tuple(t.shape) != shape:
            raise ValueError(f"{name}: expected {shape}, got {tuple(t.shape)}")

    expect("embed", w.embed, (vocab, h))
    expect("lm_head", w.lm_head, (vocab, h))
    expect("ln_final", w.ln_final, (h,))
    if len(w.layers) != c.num_hidden_layers:
        raise ValueError(f"expected {c.num_hidden_layers} layers, got {len(w.layers)}")

    for i, layer in enumerate(w.layers):
        expect(f"layers.{i}.ln1", layer.ln1, (h,))
        expect(f"layers.{i}.ln2", layer.ln2, (h,))
        expect(f"layers.{i}.wq", layer.wq, (qd, h))
        expect(f"layers.{i}.wk", layer.wk, (kvd, h))
        expect(f"layers.{i}.wv", layer.wv, (kvd, h))
        expect(f"layers.{i}.wo", layer.wo, (h, qd))
        expect(f"layers.{i}.w_gate", layer.w_gate, (inter, h))
        expect(f"layers.{i}.w_up", layer.w_up, (inter, h))
        expect(f"layers.{i}.w_down", layer.w_down, (h, inter))
        if layer.q_norm is not None:
            expect(f"layers.{i}.q_norm", layer.q_norm, (c.head_dim,))
            expect(f"layers.{i}.k_norm", layer.k_norm, (c.head_dim,))
