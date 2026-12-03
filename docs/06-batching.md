# 06 — Batching, part 1: one forward, many sequences

Stage 6 goal: make the engine serve **N independent requests** instead of one.

Stage 5 has exactly two single-sequence assumptions: the cache is allocated with
`batch_size=1`, and the loop owns one `history` list. Removing them is the whole
stage, and it lands in three parts:

| part | what it adds |
|---|---|
| **1 — this file** | a batched forward: slot-addressed cache, per-row positions and masks |
| 2 | `SequenceState` + static `generate_batch` |
| 3 | a continuous scheduler: admission, removal, compaction |

Part 1 is pure mechanism. There is no scheduler yet, so the numbers below
measure the batched forward, not the engine — but they prove that N sequences
can share one forward pass without seeing each other.

```bash
python -m pytest tests/test_batch_cache.py tests/test_batched_forward.py tests/test_ops.py
```

**Result:** 36 new tests (144 total). Batched prefill and decode reproduce the
stage-3 single-sequence logits to `1e-4` in fp32, with identical argmax.

---

## 1. Why batching works

Decode is memory-bandwidth-bound. One token requires streaming every weight
through the GPU, and the weights do not change:

```
B=1:  1.2 GiB of weights read -> 1 token
B=4:  1.2 GiB of weights read -> 4 tokens
```

The arithmetic per token grows, but the expensive part — the weight read — is
shared. Aggregate throughput should therefore rise with `B` until compute or
attention becomes the limit. Prefill is already compute-bound, so the win there
is smaller; the point of batching is decode.

The KV cache is what makes this possible: each row keeps its own history, so a
single GEMM can process one new token for every row at once.

---

## 2. The one idea: slots + `rows`

`KVCache` hard-codes "this cache is sequence 0". `BatchKVCache` stores a **pool**
of sequences and lets each forward select which slots it touches:

```
k[layer] : [max_batch, n_kv_heads, max_seq_len, head_dim]
v[layer] : [max_batch, n_kv_heads, max_seq_len, head_dim]

lengths  : [max_batch]   tokens cached in each slot
rows     : [R]           slots participating in THIS forward
starts   = lengths[rows] [R]   first absolute position of each row
```

Everything follows from `rows`:

- **admit a request**: `add_slot()` returns `s`; `set_rows([s])`; the forward is
  literally `B=1` and cannot touch active slots `0..s-1`;
- **decode the batch**: `set_rows(range(num_slots))`;
- **finish a request**: compact once, after the step.

No copying on admission. A slot is a preallocated slice of the buffer; `rows` is
the indirection that makes it addressable independently.

---

## 3. `BatchKVCache`

The per-slot layout is unchanged from stage 3 — head dimension innermost, one
buffer per layer for K and V. The new state is the slot bookkeeping.

| member | meaning |
|---|---|
| `max_batch_size` | slots allocated |
| `max_seq_len` | capacity of every slot |
| `num_slots` | active sequences, contiguous `0..num_slots-1` |
| `lengths` | `[max_batch]` long tensor, tokens cached per slot |
| `rows` | `[R]` long tensor, slots in the current forward |
| `starts` | `lengths[rows]`, the absolute position of each row |
| `batch_size` | `len(rows)` — the forward's batch, **not** `num_slots` |

API:

```python
c = BatchKVCache(config, max_batch_size=4, max_seq_len=2048,
                 device="cuda", dtype=torch.bfloat16)

slot = c.add_slot()             # 0, 1, ... ; resets that slot's length
c.set_rows([slot])              # prefill this slot only
logits = model(prompt, cache=c, logits_to_keep=1)

c.set_rows(range(c.num_slots))  # one batched decode for all active rows
logits = model(last_tokens, cache=c, logits_to_keep=1)

c.select([0, 2])                # keep two slots, renumber 0..1
c.reset()                       # empty the pool
```

### `write` has two shapes

`write(layer_idx, k, v)` keeps the stage-3 signature, so `Model._attention_block`
does not change at all.

**Decode (`T == 1`)** — every row has a different start, so this must be a
per-row scatter, not a slice:

```python
starts = lengths[rows]                      # e.g. [3, 5]
k_buf[layer][rows, :, starts] = k[:, :, 0]  # row 0 -> col 3, row 1 -> col 5
```

**Prefill (`T > 1`)** — a slice is only valid when all selected rows share a
start. New slots all start at 0, so grouped equal-length prefill is the common
case. If starts differ, the cache refuses loudly instead of writing garbage:

```python
if not torch.all(starts == starts[0]):
    raise ValueError("multi-token write needs equal starts per row")
```

`write` returns the **selected rows'** history up to `max(starts) + T`. Rows with
shorter histories have stale columns in that tail; the per-row mask hides them.

### `advance` is once per forward

`write` never moves `lengths`. `Model.forward` calls `cache.advance(T)` once,
after every layer has written. Advancing inside `write` would make layer 1 write
at offset `T`.

### Compaction is the stage-7 motivation

`select(keep)` moves only the used prefix of each slot:

```python
max_len = lengths[keep].max()
k[layer][:n, :, :max_len] = k[layer][keep, :, :max_len]
v[layer][:n, :, :max_len] = v[layer][keep, :, :max_len]
lengths[:n] = lengths[keep]
```

This is `O(batch × sequence length)` per finish. It is exactly the copy that the
paged cache removes in stage 7.

Memory for Qwen3-0.6B (112 KiB per token, bf16):

| batch | 2048 tokens | 4096 tokens |
|---|---|---|
| 4 | ~896 MiB | ~1.75 GiB |
| 8 | ~1.75 GiB | ~3.5 GiB |

---

## 4. The per-row mask

`causal_mask` builds one triangle shared by the whole batch. With continuous
decode, row `b` is at a different absolute position, so the mask needs a row
axis:

```python
def batched_causal_mask(starts, t, dtype, device):
    total = int(starts.max()) + t
    pos = starts[:, None] + torch.arange(t, device=device)   # [B, T]
    cols = torch.arange(total, device=device)
    allowed = cols[None, None, :] <= pos[:, :, None]         # [B, T, total]
    mask = torch.zeros(len(starts), 1, t, total, dtype=dtype, device=device)
    return mask.masked_fill(~allowed[:, None], torch.finfo(dtype).min)
```

Row `b`, local token `i` sits at `starts[b] + i` and may attend to every cached
column `c <= starts[b] + i`.

```
starts = [0, 3], T = 2, total = 5

row 0:  [0, -inf, -inf, -inf, -inf]
        [0,    0, -inf, -inf, -inf]

row 1:  [0,    0,    0,    0, -inf]
        [0,    0,    0,    0,    0]
```

The `[B, 1, T, total]` shape broadcasts over query heads, so it plugs into
`gqa_attention`'s `[B, Hq, T, total]` scores unchanged. For `B=1` it is
byte-identical to `causal_mask(t, ..., start=s)`; that identity is a test.

---

## 5. `Model.forward`

Only the position and mask setup branches. The layer loop is untouched.

```python
batched = isinstance(cache, BatchKVCache)
if batched:
    starts = cache.starts
else:
    start = cache.length if cache is not None else 0

if position_ids is None:
    if batched:
        position_ids = starts[:, None] + torch.arange(T, device=device)
    else:
        position_ids = torch.arange(start, start + T, device=device).unsqueeze(0)

mask = (batched_causal_mask(starts, T, h.dtype, device) if batched
        else causal_mask(T, h.dtype, device, start=start))
```

RoPE already accepts arbitrary `[B, T]` position tensors, so per-row positions
need no further work.

### `logits_to_keep`

A batched prefill of `B=4, T=512` would materialize `[4, 512, 151936]` logits —
about **593 MiB** of bf16 you immediately throw away. `logits_to_keep=1` slices
the hidden states before `lm_head`:

```python
if logits_to_keep is not None:
    h = h[:, -logits_to_keep:, :]
return F.linear(h, self.weights.lm_head)
```

For generation, only the last position predicts the next token.

---

## 6. How we know it is right

The reference is always the stage-3 single-sequence path.

**Cache invariants** (`tests/test_batch_cache.py`, 24 tests)

- initial state, contiguous slot allocation, overflow, `rows` validation;
- prefill writes only the selected slot;
- decode writes at each row's own offset — the test that catches
  `starts = lengths[0]`;
- `advance` moves only selected rows, once per forward;
- per-row history shape and contents;
- multi-token writes require equal starts;
- per-row overflow is loud;
- `select` moves K, V, and `lengths` together, in the given order;
- a decode write performs no host sync (the `.item()` regression guard);
- empty selection, reset, `memory_bytes`, `repr`.

**Mask parity** (`tests/test_ops.py`, 5 new tests)

- `B=1` equals `causal_mask` for `start=0` and `start>0`;
- each row allows exactly the expected columns;
- no row is fully masked (a fully masked row makes softmax NaN).

**Batched forward parity** (`tests/test_batched_forward.py`, 7 tests)

- batched prefill of two different prompts matches two independent prefills;
- batched decode with per-row lengths matches individual cached decode;
- **poisoned slot**: slot 0 filled with random K/V and a fake length, slot 1
  prefilled alone — output unchanged;
- `logits_to_keep=1` matches the last position of a full forward;
- `batch_size` reflects `rows`, not `num_slots`;
- mismatched batch and invalid `logits_to_keep` fail loudly.

```
tests/test_batch_cache.py      22 passed
tests/test_batched_forward.py   7 passed
full suite                    144 passed
```

---

## 7. The traps

| symptom | cause |
|---|---|
| one request's output depends on its batch neighbours | wrote with a slice instead of `rows` indexing |
| decode writes at the wrong column | used `lengths[0]` instead of `lengths[rows]` |
| output drifts after a row finishes | shared `length` instead of per-row `lengths` |
| cache advances too fast | `advance` called per layer, not once per forward |
| compaction corrupts one row | copied K but not V, or skipped `lengths` |
| mask allows future tokens | `total = max(starts) + T` off by one |
| prefill overwrites a slot | `rows` not set before the forward |
| `batch_size` mismatch error | compared `num_slots` instead of `len(rows)` |
| OOM on batched prefill | `[B, T, V]` logits materialized; use `logits_to_keep=1` |
| attention is NaN | a row was fully masked |
| decode is ~20% slower than `KVCache` | `.item()` inside the per-layer write path syncs the GPU |

---

## 8. Cost

No end-to-end number yet: with no scheduler, any batch benchmark measures the
forward pass, not the engine. That comparison lands in part 3.

`scripts/bench_batch.py` isolates the mechanism: 512-token prompts, bf16, a
fixed decode token (no sampling), 1 warmup + 3 measured runs, median. At a
healthy memory clock (7001 MHz, P0):

| batch | ms/step | aggregate tok/s | vs B=1 | peak VRAM |
|---|---|---|---|---|
| 1 | 15.08 | 66.3 | 1.00× | 1.23 GiB |
| 2 | 18.27 | 109.4 | 1.65× | 1.34 GiB |
| 4 | 24.18 | 165.5 | 2.50× | 1.57 GiB |
| 8 | 36.09 | 221.6 | 3.34× | 2.02 GiB |

Reproduce with:

```bash
nvidia-smi --query-gpu=clocks.mem,pstate --format=csv,noheader
python scripts/bench_batch.py models/Qwen3-0.6B --prompt-tokens 512
```

Two things worth noticing:

- **The scaling is sub-linear at long context.** B=4 reaches 2.5×, not 4×,
  because attention work and the per-row KV read grow with context while the
  weight read is shared. At 128-token prompts the same run reaches 3.5×.
- **B=1 is ~7% slower than `KVCache`** (15.1 ms vs 14.0 ms for stage 5). That is
  the price of slot indirection: a per-row scatter instead of a contiguous
  slice. It is small, and it disappears as a fraction as the batch grows.

### The first version was 23% slower

The initial `BatchKVCache.write` computed `end = int(starts.max().item())`
inside the per-layer write, and `batched_causal_mask` called `.item()` again.
That is **29 host syncs per decode forward** (28 layers + the mask): the GPU is
barriered after every layer, so launches never overlap.

Measured at B=1, 512 tokens:

| version | ms/step |
|---|---|
| `KVCache` (stage 3) | 11.9 |
| `BatchKVCache`, `.item()` per layer | 14.7 |
| `BatchKVCache`, host length mirror | 12.4 |

The fix is to keep a Python `_lengths` mirror next to the GPU tensor. Slicing,
overflow checks, and the mask width use the host copy; the GPU tensor is only
for indexing and introspection. `batched_causal_mask(..., total=...)` accepts
the width from the caller so it never syncs. `tests/test_batch_cache.py::
test_decode_write_does_not_sync` pins this: it monkeypatches `.item()` and
asserts a decode write calls it zero times.

At 512-token prompts the remaining gap to `KVCache` is ~1 ms/step.

---

## 9. What's next

Part 2 adds `SequenceState` (the stage-5 loop body, per request) and
`generate_batch` (all requests admitted up front). The gate: for every row,
static batching must produce the same ids as stage-5 `generate` on that prompt
alone.

Part 3 adds the continuous scheduler: admit at iteration boundaries, decode all
active rows, compact finished slots. That is where `BatchKVCache.select` starts
earning its keep — and where the paged cache becomes obviously necessary.
