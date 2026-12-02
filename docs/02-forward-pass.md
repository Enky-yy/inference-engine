# 02 — The forward pass, from scratch

Stage 2 goal: turn weights + token ids into logits, with no HuggingFace model
code, and prove it with a numerical comparison.

```bash
python scripts/compare_logits.py models/Qwen3-0.6B --layers
python -m pytest tests/test_ops.py tests/test_forward.py
python scripts/bench_ours.py models/Qwen3-0.6B
```

**Result on Qwen3-0.6B, fp32:** `max |ours − HF| = 1.6e-5`, identical argmax on
every position. In bf16 the gap is ~1e-2, which is bf16's own precision, not a
bug.

---

## 1. The whole model in one picture

Every layer is the same two blocks, each wrapped in a residual connection:

```
h = h + Attention(RMSNorm(h))     # "pre-norm"
h = h + MLP(RMSNorm(h))
```

Then a final norm and the unembedding. That's it. The layer count (28) is the
only thing repeated.

Why **pre-norm**? Normalizing the input to each block keeps the residual stream
its own clean highway: gradients (and later, our ability to inspect `h`) flow
from layer 0 to 27 without being repeatedly squashed. GPT-2 was post-norm;
every modern model is pre-norm.

---

## 2. Shapes, step by step

For `B=1`, `T` tokens, Qwen3-0.6B (`H=1024`, `Hq=16`, `Hkv=8`, `D=128`,
`I=3072`, `V=151936`):

| step | operation | shape |
|---|---|---|
| 0 | `input_ids` | `[B, T]` |
| 1 | embedding lookup | `[B, T, 1024]` |
| 2 | `ln1` | `[B, T, 1024]` |
| 3 | `q = n @ Wqᵀ` | `[B, T, 2048]` → `[B, 16, T, 128]` |
| 4 | `k, v = n @ Wkᵀ, n @ Wvᵀ` | `[B, T, 1024]` → `[B, 8, T, 128]` |
| 5 | `q_norm`, `k_norm` (per head) | `[B, 16/8, T, 128]` |
| 6 | RoPE on q, k | unchanged |
| 7 | `repeat_kv(k, 2)`, same for v | `[B, 16, T, 128]` |
| 8 | `scores = q @ kᵀ / √D` | **`[B, 16, T, T]`** |
| 9 | `+ causal mask`, softmax(fp32) | `[B, 16, T, T]` |
| 10 | `attn = probs @ v` | `[B, 16, T, 128]` |
| 11 | merge heads, `@ Woᵀ` | `[B, T, 1024]` |
| 12 | residual add | `[B, T, 1024]` |
| 13 | `ln2`, `gate/up`, SwiGLU, `down` | `[B, T, 3072]` → `[B, T, 1024]` |
| 14 | residual add | `[B, T, 1024]` |
| 15 | `ln_final` | `[B, T, 1024]` |
| 16 | `logits = h @ W_lmᵀ` | **`[B, T, 151936]`** |

Two of these tensors dominate memory, and both are why real kernels exist:

- **`[B, 16, T, T]` scores.** At `T=512` that's 8 MiB per layer; at `T=4096`
  it's 537 MiB *per layer*. Flash-attention exists to never materialize it.
- **`[B, T, 151936]` logits.** At `T=512` that's 155 MiB in bf16 — and this is
  why inference engines often compute logits only for the **last** position
  during decode.

---

## 3. The five traps

These are the mistakes that produce fluent-looking garbage instead of an
exception. Every one of them is covered by a test.

1. **`head_dim` is not `hidden/heads`.** Qwen3: 1024/16 = 64, but `head_dim` is
   128, so `Wq` is `[2048, 1024]`. Using 64 raises a shape error here — but in
   a lazier implementation it just silently reshapes the wrong way.
2. **QK-norm order.** Qwen3 normalizes each head's q and k **before** RoPE.
   Doing it after still runs and still produces plausible token distributions.
3. **GQA expansion is interleaved.** `repeat_interleave`, not `repeat`.
   `torch.repeat` gives `[kv0, kv1, kv0, kv1]` instead of
   `[kv0, kv0, kv1, kv1]` — every head gets the wrong KV pair, and the model
   still speaks English.
4. **RMSNorm dtype.** Upcast to fp32 for the mean-square, cast back **before**
   scaling by the weight (to match HF exactly). In bf16 the difference is ~1e-2.
5. **Softmax in fp32.** Attention scores routinely exceed 20; exponentiating
   them in bf16 loses the comparisons that decide which token is attended.

---

## 4. How we know it's right

Three layers of validation, cheapest first:

1. **`tests/test_ops.py`** — each primitive against HF's own function:
   `Qwen3RMSNorm`, `Qwen3RotaryEmbedding`, `apply_rotary_pos_emb`,
   `eager_attention_forward`, `repeat_kv`. No model download needed.
2. **`tests/test_forward.py`** — full logits vs HF in fp32, three prompts,
   tolerance `1e-4`, plus argmax equality.
3. **`scripts/compare_logits.py --layers`** — per-layer residual comparison.
   This is the debugging tool: it tells you *which layer* diverges.

The per-layer trace is the interesting one:

```
embed      0.0e+00
layer 0    0.0e+00
layer 1    0.0e+00
layer 2    1.2e-07
...
layer 27   1.5e-04     <- activation magnitude here is ~10^2
final     1.5e-05
logits    1.6e-05
```

Zero at the start, then smooth fp32 rounding drift. That curve is the signature
of a *correct* implementation. A bug looks like a step change — 0.0, 0.0, then
1.3 suddenly at layer 7 — which immediately localizes it to layer 7.

---

## 5. Performance: and now the point of stage 3

```
                 ours (no cache)     HF (KV cache)
prefill             5112 tok/s         7264 tok/s
decode               9.3 tok/s           80.0 tok/s
peak VRAM            1.42 GiB            1.38 GiB
```

(Numbers move with the laptop's clock; these are from a healthy 7001 MHz /
~157 GB/s run. See `bench/README.md`.)

Two separate gaps:

**Prefill, 1.4×.** HF dispatches to PyTorch's fused SDPA kernel; we materialize
the `[B,H,T,T]` score matrix and softmax it ourselves. Writing and re-reading
hundreds of MiB of scores costs real time on any memory-limited GPU. Stage 9
fuses this.

**Decode, 8.6×.** This is the one that matters. We perform a full 512-token
prefill for *every single token*, because there is no cache. HF processes one
token per step and reads only the new K/V.

Per-step latency is flat at ~100 ms in our benchmark (1.12× from first to last)
purely because 16 extra tokens are noise next to 512. Push to a few thousand
tokens and it starts climbing linearly — and total work climbs quadratically:

```
work for n tokens without cache = Σ (prompt + i)  ∝  n²
work for n tokens with cache    = prompt + n      ∝  n
```

That single idea is stage 3.
