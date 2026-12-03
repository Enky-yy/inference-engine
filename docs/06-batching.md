# 06 — Batching: one forward, many sequences

Stage 6 goal: make the engine serve **N independent requests** instead of one.

Stage 5 has exactly two single-sequence assumptions: the cache is allocated with
`batch_size=1`, and the loop owns one `history` list. Removing them is the whole
stage, and it lands in three parts:

| part | what it adds |
|---|---|
| **1 — batched forward** | a slot-addressed cache, per-row positions and masks |
| **2 — static batching** | `SequenceState`, `Scheduler`, `generate_batch`; all requests admitted up front |
| 3 | continuous admission, the end-to-end benchmark, the scoreboard |

Parts 1 and 2 are implemented. Part 1 is pure mechanism: N rows share one
forward without seeing each other. Part 2 wraps that forward in a per-request
state machine and a scheduler loop — the same loop part 3 drives with arrivals
that happen mid-flight.

```bash
python -m pytest tests/test_batch_cache.py tests/test_batched_forward.py \
                 tests/test_ops.py tests/test_batching.py tests/test_scheduler.py
```

**Result:** 70 new tests (178 total). Batched prefill and decode reproduce the
stage-3 single-sequence logits to `1e-4` in fp32, with identical argmax, and
static batching reproduces stage-5 `generate` id-for-id on every row.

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
row_starts = {self._lengths[r] for r in self._row_list}
if len(row_starts) != 1:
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

**Per-request rules** (`tests/test_batching.py`, 13 tests, no model)

- the `accept` truth table: append / stream / feed back for a normal token, EOS,
  and the length cap;
- EOS is never appended, streamed, or fed; a flush tail is;
- `decode_steps` is untouched by `accept` — the scheduler owns it;
- `queue_s`, `ttft_s`, and `itl_s` arithmetic.

**Schedule shape and the oracle** (`tests/test_scheduler.py`, 21 tests)

- a deterministic fake model pins the exact forward trace: three serial
  prefills, then one `(3, 1)` decode;
- `max_batch_size=1` serialises without changing any output;
- a row that finishes mid-batch leaves `active[i].slot == i`;
- EOS on one row finishes it at prefill while its neighbours run to the cap;
- per-request streaming, zero-token requests that skip the model, seeded RNG;
- validation and public exports;
- four gated fp32 tests compare `generate_batch` against stage-5 `generate`:
  ragged prompts, mixed caps with admission across steps, per-request
  repetition penalty, and an extra stop token at prefill.

```
tests/test_batch_cache.py       24 passed
tests/test_batched_forward.py    7 passed
tests/test_batching.py          13 passed
tests/test_scheduler.py         21 passed
full suite                     178 passed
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
| a row's output depends on batch composition | one `Sampler` shared across requests, or history not per request |
| `IndexError: row index out of range` after a completion | slots renumbered by walking the unfiltered `active` list |
| slots drift after every step | compaction skipped while `keep != range(len(keep))` |
| a new row waits a whole step for its second token | admission placed after the decode |
| decode slows down at long context | compaction copied K/V on a step where nothing finished |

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

## 9. Part 2 — static batching

Part 1 proved that N rows can share a forward. Part 2 decides *which* rows share
it and what happens to each one's output.

The whole design is one sentence:

> **Static batching is a scheduler whose arrivals all happen at step 1.**

So there is one loop. Part 3 adds requests while it runs; it does not rewrite it.

### `SequenceState`

`engine/batching.py` moves stage 5's loop body into a per-request object. The
fields that matter:

| field | why |
|---|---|
| `slot` | cache slot, not list index; the two differ while a step is in flight |
| `history_ids` | prompt + generated, for the repetition penalty |
| `next_token` | the token to feed next; `None` means "do not decode this row" |
| `decode_steps` | decode forwards *this row* participated in |
| `arrival_at` | first moment the request existed, for queue time and TTFT |

`accept(token, now)` is the only place that decides append / stream / feed back.
It is stage 5's `generate` body, line for line:

| event | appended | streamed | fed back | `decode_steps` |
|---|---|---|---|---|
| normal token | yes | yes | yes | +1 per decode forward |
| EOS | no | no | no | unchanged |
| length cap | yes | yes | no | unchanged |

`decode_steps` is incremented by the scheduler, not by `accept`: it counts
forwards, not tokens. That is what preserves the stage-5 truth table — EOS on
the first token means 0 decode forwards, and so does a length cap on the first
token.

### `Scheduler.step()`

Three phases, in this order:

```python
def step(self):
    # 1. admit FIFO while there is a free slot
    while self.pending and self.cache.num_slots < self.max_batch_size:
        req = self.pending.popleft()
        self._prefill(req)          # B=1 forward for this prompt
        if req.finished:
            done.append(req)        # EOS was the very first token
        else:
            self.active.append(req)

    # 2. one decode forward for every active row
    if self.active:
        self._decode(self.active)

    # 3. drop finished rows, then renumber slots
    keep = [r.slot for r in self.active if not r.finished]
    self.active = [r for r in self.active if not r.finished]
    if keep != list(range(len(keep))) or len(keep) != self.cache.num_slots:
        self.cache.select(keep)
        for i, req in enumerate(self.active):
            req.slot = i
```

Admission is deliberately before decode: a row that just prefilled joins the
same decode, so it never waits a whole step for its second token. Admission is
one row at a time in 6b; grouped equal-length prefill is a 6c optimization.

The invariant after phase 3:

```python
active[i].slot == i
cache.num_slots == len(active)
```

`BatchKVCache.select(keep)` renumbers slots in `keep` order, and `keep` is built
from `active` in order, so renumbering the *filtered* list is enough. Getting
this wrong is subtle: walking the unfiltered list with `enumerate` leaves a
hole whenever a middle row finishes, and the next `set_rows` points past the
cache. `test_mid_batch_completion_keeps_slots_compact` is the regression.

### Why each row keeps its own sampler

A single batched `Sampler` call would share one `torch.Generator` and one
repetition history. Then a request's tokens would depend on which neighbours it
happened to be batched with. Instead:

```python
token = req.sampler(logits[i : i + 1], history=self._history(req)).item()
```

That is one host sync per row per step. If a profile says it matters, collect
the ids and call `.tolist()` once; correctness does not change.

### `generate_batch`

The wrapper exists so callers do not manage slots:

```python
results = generate_batch(
    model, tokenizer, prompts, samplers,
    configs=None, on_token=None,
    max_batch_size=None,   # defaults to len(prompts)
    max_seq_len=None,      # defaults to max(prompt + new tokens)
)
```

Results come back in `add()` order, not completion order.

### Timing semantics

- `queue_s = prefill_started_at - arrival_at` — time spent in `pending`. With
  static arrivals the first row is ~0; later rows include the earlier prefills,
  because 6b admits one row at a time.
- `ttft_s = first_token_at - arrival_at` — includes the queue. For a single
  request this is identical to stage 5; for row 3 it is the latency the caller
  actually sees.
- `itl_s` divides by that row's `decode_steps`, so EOS-at-prefill reports 0.

`max_new_tokens == 0` skips the prefill entirely: stage 5 prefills and throws
the logits away. The output fields (`token_ids`, `text`, `stop_reason`,
`decode_steps`) match; `prefill_s` does not. The docstring says so.

### The gate

`tests/test_scheduler.py` loads the fp32 model and compares
`generate_batch(...)` against stage-5 `generate(...)` row by row: ids, text,
stop reason, decode-step count. fp32, not bf16, because batched GEMM changes
bf16 logits by ~0.2 and can flip an argmax.

Cases: ragged prompts; mixed `max_new_tokens`; `max_batch_size=2` so admission
crosses steps; per-request repetition penalty; and an extra stop token that
fires at prefill for one row while its neighbours run to the cap.

---

## 10. What's next

Part 3 turns static admission into continuous admission: add a request while
the loop is running, admit it at the next step boundary, and let it join the
existing decode batch. The scheduler already has the shape — `pending` is a
deque and `step()` admits before decoding — so the work is tests that add
mid-flight, a streaming/end-to-end benchmark (`bench_batch.py --e2e`), and the
stage-6 scoreboard row.

That is also where `BatchKVCache.select` starts costing real time: one
compaction per finished request, `O(active × sequence length)` per layer. Stage
7's paged cache removes that copy.

