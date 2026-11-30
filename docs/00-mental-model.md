# 00 — How an inference engine works

An inference engine is not "a fast `model.forward()`". It is a system that
answers one question repeatedly, under a deadline:

> Given a sequence of tokens and a pile of weights, what is the next token —
> and how do I produce it without re-reading 1.2 GB of weights more often than
> I absolutely have to?

Everything else is a consequence of that sentence.

---

## 1. Two phases that look nothing alike

| | **Prefill** | **Decode** |
|---|---|---|
| Input | the whole prompt, at once | one token |
| Work | `n_prompt` tokens through the network | 1 token through the network |
| Shapes | `[1, n, hidden]` — wide | `[1, 1, hidden]` — narrow |
| Bottleneck | **compute** (big GEMMs keep the GPU busy) | **memory bandwidth** (weights are re-read every token) |
| Metric | TTFT — time to first token | tok/s |
| Latency | tens to hundreds of ms | ~10 ms per token |

Same weights, same code, completely different performance regime. Real engines
schedule them separately, which is why stages 6 and 7 exist.

### Why decode is bandwidth-bound

Decode multiplies a 1×1024 activation vector by a 1024×2048 weight matrix.
That is 2 MFLOP against 4 MB of weight data. Arithmetic intensity ≈ 0.5
FLOP/byte. A modern GPU wants ~100+ FLOP/byte before it is compute-limited.
So during decode the tensor cores sit idle waiting for memory.

For our model, in bf16:

```
weights                ≈ 1.19 GB
decode ceiling         = measured_bandwidth / 1.19 GB
```

**Measure the bandwidth, never trust the spec sheet.** On this machine
(`python scripts/bench_hardware.py`):

| | spec | measured (now) | measured (best seen) |
|---|---|---|---|
| memory bandwidth | ~192 GB/s | **15.2 GB/s** | 157 GB/s |
| bf16 compute | ~25 TFLOPS | **4.9 TFLOPS** | 19.6 TFLOPS |
| decode ceiling (0.6 B) | 161 tok/s | **12.7 tok/s** | 132 tok/s |

Laptop GPUs power-throttle, and this one is currently pinned at 810 MHz memory
clock (max 7001) — the EC is limiting power. The 157 GB/s row is what the same
GPU did briefly, right after the thermal profile was changed, before it settled
back. **Always measure immediately before you conclude anything**, and re-run
`bench_hardware.py` after any hardware change. See `bench/results/hardware.json`.

The lesson survives either way: **decode speed is set by bytes-read-per-token
divided by whatever bandwidth you actually have.** Throttled, the ceiling is 13
tok/s; healthy, 132. The optimizations in later stages (fewer bytes via
quantization, more tokens per byte-read via batching) work either way — and are
*more* valuable when bandwidth is scarce.

No kernel, no compiler flag, and no amount of `torch.compile` can beat the
measured ceiling while the weights are bf16 and read once per token. **The only
ways past it are to read fewer bytes** (quantization, stage 8) **or to amortize
the read over more tokens** (batching, stage 6).

---

## 2. The KV cache

Attention at position *t* needs the keys and values of every position ≤ *t*.
Without a cache, generating token *n* recomputes all *n* previous tokens:
total work for *n* tokens is O(n²). The cache stores K and V per layer, per
token, so decode does O(n) new work per token instead of O(n²) overall.

The price is memory, and it is not small:

```
KV bytes per token = 2 * n_layers * n_kv_heads * head_dim * dtype_bytes
                   = 2 * 28 * 8 * 128 * 2
                   = 114,688 B  ≈ 112 KiB
```

| context | KV cache (1 sequence) |
|---|---|
| 2 048 | 224 MiB |
| 4 096 | 448 MiB |
| 8 192 | 896 MiB |

That is why *paged* KV memory (stage 7) and *continuous batching* (stage 6) are
the defining features of vLLM-style engines: naive per-request preallocation
wastes most of it.

> Note `n_kv_heads`, not `n_heads`. GQA shrinks the cache by the group factor
> (16/8 = 2× here). This is the single biggest reason modern models fit.

---

## 3. The four problems every engine solves

1. **Arithmetic** — implement the transformer exactly right (stages 2–3).
   Everything is validated against HuggingFace logits; a wrong head_dim or a
   missing RoPE offset produces fluent-looking garbage, not an exception.
2. **Sampling** — turn logits into a token: greedy, temperature, top-k, top-p
   (stage 4). Cheap, but where most "why is my model weird" bugs live.
3. **Memory** — KV cache layout, allocation, eviction, quantization (stages 3,
   7, 8). This is where most of the engineering effort in real engines goes.
4. **Scheduling** — many requests, one GPU, latency vs throughput (stage 6).
   The scheduler decides what runs in each forward pass.

A useful way to read the codebase: `model.py` is problem 1, `sampler.py` is 2,
`cache.py`/`paged_cache.py` is 3, `scheduler.py` is 4, and `server.py` is the
front door.

---

## 4. Roadmap

| stage | build | verified against |
|---|---|---|
| 0 | HF baseline + this doc | measured numbers |
| 1 | config, loader, tokenizer | checkpoint accounting |
| 2 | naive full forward | HF logits |
| 3 | KV cache decode | stage 2 logits |
| 4 | sampling | statistical tests |
| 5 | generation loop, streaming | manual spot checks |
| 6 | static → continuous batching | throughput curve |
| 7 | paged KV cache | stage 3 logits |
| 8 | int8/int4 weight quantization | quality delta |
| 9 | compile, CUDA graphs, Triton, HTTP API | end-to-end |

Each stage keeps the previous stage's tests green. That is the safety net: when
stage 6 breaks, we know it is the scheduler, not the attention math.
