# 01 — What is inside a checkpoint

Stage 1 goal: know exactly which tensors exist, what shape they are, and how
many bytes they cost — *before* writing a single line of model code.

```bash
python scripts/download_model.py            # -> models/Qwen3-0.6B
python scripts/inspect_model.py models/Qwen3-0.6B
```

---

## Files that matter

| file | role |
|---|---|
| `config.json` | architecture hyperparameters — the contract |
| `model.safetensors` (or `*.index.json` + shards) | the weights |
| `tokenizer.json` / `vocab.json` / `merges.txt` | text ↔ ids |

We deliberately do not download `.bin` (pickle) copies or ONNX exports. One
format, one loader.

Large models are split into shards with an index:

```json
{"weight_map": {"model.layers.0.self_attn.q_proj.weight": "model-00001-of-00004.safetensors", ...}}
```

Our loader reads the index and streams shard by shard, casting each tensor as
it arrives, so peak host memory stays near one shard instead of the whole
model. That habit costs nothing at 0.6 B and saves you at 70 B.

---

## Tensor inventory (one layer)

For Qwen3-0.6B: `hidden = 1024`, `heads = 16`, `kv_heads = 8`, `head_dim = 128`,
`intermediate = 3072`.

| HF name | ours | shape | notes |
|---|---|---|---|
| `model.embed_tokens.weight` | `embed` | `[151936, 1024]` | 155.6 M params — a quarter of the model |
| `…input_layernorm.weight` | `ln1` | `[1024]` | RMSNorm gain, no bias |
| `…self_attn.q_proj.weight` | `wq` | `[2048, 1024]` | 16 heads × 128 |
| `…self_attn.k_proj.weight` | `wk` | `[1024, 1024]` | 8 KV heads × 128 |
| `…self_attn.v_proj.weight` | `wv` | `[1024, 1024]` | 8 KV heads × 128 |
| `…self_attn.o_proj.weight` | `wo` | `[1024, 2048]` | back to hidden |
| `…self_attn.q_norm.weight` | `q_norm` | `[128]` | Qwen3-only; RMSNorm on each head |
| `…self_attn.k_norm.weight` | `k_norm` | `[128]` | Qwen3-only |
| `…post_attention_layernorm.weight` | `ln2` | `[1024]` | |
| `…mlp.gate_proj.weight` | `w_gate` | `[3072, 1024]` | SwiGLU gate |
| `…mlp.up_proj.weight` | `w_up` | `[3072, 1024]` | |
| `…mlp.down_proj.weight` | `w_down` | `[1024, 3072]` | |
| `model.norm.weight` | `ln_final` | `[1024]` | |
| `lm_head.weight` | `lm_head` | `[151936, 1024]` | **absent** when tied |

Multiply by 28 layers. Note there are **no biases anywhere** — `attention_bias`
and `mlp_bias` are false. RMSNorm has a gain but no shift.

### Three traps

1. **`head_dim ≠ hidden / heads`.** Qwen3-0.6B: 1024/16 = 64, but the true
   `head_dim` is 128. `q_proj` therefore outputs 2048, not 1024. Always prefer
   the explicit `head_dim` from `config.json`.
2. **GQA.** `wk`/`wv` are half the width of `wq`/`wo`. Getting this wrong
   produces a shape that still runs if you reshape carelessly, and garbage
   logits that look plausible for a few tokens.
3. **Tied embeddings.** `tie_word_embeddings: true` means `lm_head` *is*
   `embed_tokens`. There is no `lm_head.weight` in the checkpoint. Our loader
   aliases the same tensor (same storage, zero extra bytes) and
   `weights.tied_embeddings` asserts it.

---

## The accounting check

`scripts/inspect_model.py` computes the parameter count analytically from the config
and compares it to the bytes actually loaded:

```
params (analytic)      596.0 M
tensors (loaded)       596.0 MB   (bf16)
checkpoint on disk     596.0 MB
```

If those disagree, our mental model of the architecture is wrong — and stage 2
would be built on a wrong foundation. That is why this is a unit test
(`tests/test_loader.py::test_bytes_match_analytic_count`).

---

## Why we do not use `Qwen3ForCausalLM`

HuggingFace's model class is a black box that hides exactly the things we are
here to learn, and its cache API changes between minor versions. We use HF in
only two roles:

1. the **tokenizer** (re-implementing BPE teaches nothing about inference), and
2. a **reference oracle** — stage 2 compares our logits to HF's.

Everything else is ours.
