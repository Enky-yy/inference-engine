# 03 — The KV cache

Stage 3 goal: stop recomputing the prefix. Prefill once, store K/V per layer,
then make every decode step cost **one token** instead of the whole sequence.

```bash
pytest tests/test_cache.py tests/test_decode.py
python scripts/bench_ours.py models/Qwen3-0.6B           # 9.3 tok/s, no cache
python scripts/bench_ours.py models/Qwen3-0.6B --cache   # 71.6 tok/s
```

**Result:** decode goes from **9.3 to 71.6 tok/s** (7.7×) and reaches 90% of
HuggingFace's cached decode. Greedy generation is id-for-id identical to full
recomputation.

---

## 1. What attention actually needs

At position `t`, one head computes:

```
q_t   = x_t · Wq                     one vector, new
k_i   = x_i · Wk   for i = 0..t      every past position
v_i   = x_i · Wv   for i = 0..t
score_t = q_t · k_iᵀ / √D
out_t   = softmax(score_t) · v
```

The key observation: **`k_i` and `v_i` never change once token `i` has been
processed.** They depend only on `x_i`, which is fixed. Yet the naive decoder
recomputes them at every step:

```
step 1:  forward([t0])          -> recompute k,v for t0
step 2:  forward([t0, t1])      -> recompute k,v for t0, t1
step 3:  forward([t0, t1, t2])  -> recompute k,v for t0, t1, t2
```

Token `t0`'s K/V get recomputed 512 times in a 512-token generation. The cache
is simply a place to keep them.

---

## 2. The arithmetic win

With prompt length `P` and `n` generated tokens:

| | token-forwards | work |
|---|---|---|
| no cache | `Σ(P+i)` | `n·P + n²/2` |
| with cache | `P + n` | `P + n` |

For `P=512, n=512`: **392,960 vs 1,024 token-forwards**, about 384× less work.

This matters because decode is bandwidth-bound: every step must read all 1.19 GB
of weights, and the cache removes everything *else* — the redundant matmuls and
the quadratic attention over a re-grown prefix.

---

## 3. The data structure

`engine/cache.py` is two lists of tensors and an integer:

```
K, V per layer:  [batch, n_kv_heads, capacity, head_dim]
```

For Qwen3-0.6B that is `[1, 8, max_seq, 128]` per layer — **8 KV heads, not 16
query heads**. GQA expands to query heads later, inside attention.

Three decisions:

| decision | why |
|---|---|
| `torch.empty` + in-place write | no allocation and no copy per step |
| `write()` appends but does not advance | one forward touches 28 layers; the offset must move once |
| return `[:, :, :end]` | attention reads the whole history as a **view**, zero copying |

The API is deliberately small:

```python
cache = KVCache(cfg, batch_size=1, max_seq_len=512)
cache.write(layer_idx, k, v)   # -> (k_history, v_history)
cache.advance(n)               # once per forward
cache.reset()
cache.length                   # tokens written so far
cache.memory_bytes
```

### Why not `torch.cat`?

HF's `DynamicCache` does `torch.cat([cache, new_k])` every step. That allocates
a new tensor and copies the entire history:

```
step 512: copy 511 tokens of K and V for 28 layers
total copying over n steps: O(n²)
```

At `n=4096` that is gigabytes of pointless memcpy. Preallocate once, write into
the next slice, read with a view. That is the entire trick — and it is exactly
the mental model paged attention generalizes in stage 7.

---

## 4. One forward, two shapes

The cache changes four lines in `engine/model.py`. Everything else — RMSNorm,
RoPE, GQA, SwiGLU — is untouched.

```python
start = cache.length if cache is not None else 0
position_ids = torch.arange(start, start + T)     # absolute, never 0..T
mask = causal_mask(T, dtype, device, start=start) # [T, start+T]

q, k, v = project(norm(h))          # only the new tokens
q = apply_rope(q, cos, sin)
k = apply_rope(k, cos, sin)         # rotate BEFORE caching
if cache is not None:
    k, v = cache.write(layer_idx, k, v)
out = gqa_attention(q, k, v, mask)  # q is T wide, k/v are start+T wide

if cache is not None:
    cache.advance(T)                # once, after all 28 layers
```

Prefill uses `T=prompt_len`; decode uses `T=1`. Same code path.

### The generalized mask

Row `r` is a new token at absolute position `start + r`; column `c` is a cache
position. The rule is always:

```
allowed  ⇔  c ≤ start + r
```

| case | shape | effect |
|---|---|---|
| `start=0, T=512` | `[512, 512]` | classic lower triangle |
| `start=500, T=1` | `[1, 512]` | all visible — decode needs no masking |
| `start=500, T=30` | `[30, 530]` | trapezoid (chunked continuation) |

Do not special-case decode. The general rule already covers it, and one code
path means one place to be wrong.

---

## 5. The memory cost

```
112 KiB/token = 2 (K,V) × 28 layers × 8 kv heads × 128 × 2 bytes
```

| context | one sequence | eight sequences |
|---|---|---|
| 2 048 | 224 MiB | 1.75 GiB |
| 4 096 | 448 MiB | 3.5 GiB |
| 8 192 | 896 MiB | 7 GiB ❌ |

One 6 GB card fits one 8k sequence or eight 4k ones — but only if every request
actually uses its reservation. Most do not. That gap is why stage 7 replaces
the contiguous capacity axis with blocks.

---

## 6. The six traps

Each one produces fluent-looking garbage, not an exception.

1. **Positions must be absolute.** Decoding token 501 must rotate by 501, not
   0. Symptom: coherent for a few tokens, then repetition and drift.
2. **Cache rotated K.** Attention consumes post-RoPE keys. Writing before
   `apply_rope` gives a model that stays plausible for a while and then rots.
   Never re-rotate a cached key.
3. **V is not rotated.** Only Q and K get RoPE.
4. **Cache `n_kv_heads`, not `n_heads`.** `[B, 8, S, 128]`, not
   `[B, 16, S, 128]`. Expansion to 16 query heads happens inside attention.
5. **One cache per layer.** Every layer has its own `Wk`/`Wv`; 28 independent
   buffers.
6. **Advance once per forward.** If `advance(T)` sits inside the layer loop,
   layer 0 writes at offset 0 and layer 1 writes at offset `T`.

A seventh, softer one: **return the full history**. Returning
`self.k[layer][:, :, start:end]` gives attention only the new tokens, and the
model silently loses its context.

---

## 7. How we know it's right

**`tests/test_cache.py`** (16 tests, no model) pins the invariants: write does
not advance, history is appended not overwritten, `write` returns all of it,
layers and batch rows are independent, overflow is loud, `memory_bytes` matches
`config.kv_bytes_per_token()`, reset rewinds.

**`tests/test_decode.py`** (6 tests, real model) proves the math:

1. Empty-cache prefill logits equal a plain full forward.
2. Prefill `T-1` + decode the last token equals the full forward's last logits.
3. **Every** incremental step equals the full forward at that position — this
   localizes an off-by-one at the first bad token.
4. **Greedy identity:** 20 tokens with the cache are id-for-id identical to 20
   tokens by full recompute.

The greedy test is the real gate. A wrong RoPE position, a wrong mask offset,
or caching unrotated K all survive a single logit check and die here within a
handful of tokens. It passes exactly.

```
56 passed in 15.5s
```

---

## 8. Performance

Same 512-token prompt, 16–32 generated tokens, bf16, healthy GPU
(7001 MHz memory, ~157 GB/s):

| | prefill | decode | peak VRAM |
|---|---|---|---|
| HF (sdpa, KV cache) | 7264 tok/s | **80.0 tok/s** | 1.38 GiB |
| ours, no cache | 5112 tok/s | **9.3 tok/s** | 1.42 GiB |
| ours, KV cache | 5222 tok/s | **71.6 tok/s** | 1.33 GiB |

- **7.7× faster decode** than stage 2.
- **90% of HF**, whose attention is a fused SDPA kernel while ours materializes
  scores, repeats KV heads, and calls into Python per layer.
- Peak VRAM *drops*, because decode no longer creates `[B, 16, T, T]` scores
  over the entire prefix.
- The first decode step is 32 ms; steady state is 14 ms. The first step is a
  new attention shape (513 keys instead of 512), so cuBLAS autotunes it. The
  median is the honest number.

Prefill is unchanged by the cache, as it must be: prefill *is* a full forward.
The remaining prefill gap (5222 vs 7264) is the unfused attention kernel that
stage 9 addresses.

---

## 9. What's next

This cache is **contiguous and single-sequence**. Every later stage changes one
of those adjectives:

- **Stage 4 — sampling:** the cache produces logits; a sampler turns logits
  into the next token, and then into text. Greedy is the easy case the tests
  already use; temperature, top-k, top-p and repetition penalties are the real
  subject.
- **Stage 6 — batching:** add a batch axis and a scheduler that decides which
  rows advance each step.
- **Stage 7 — paging:** split the capacity axis into blocks; `write()` becomes
  a block-table lookup. The attention math does not change.
- **Stage 8 — quantized cache:** K/V in int8 halves the 112 KiB/token.

The math never moves again after this stage. That is why it was worth building
carefully.
