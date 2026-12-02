# 05 — Generation: from logits to text

Stage 5 goal: connect the pieces into an actual text generator.

```
prompt ids --prefill--> KV cache --logits--> sample --> token
                           ^                           |
                           +------ decode one <-------+
```

Stages 2–4 built the forward pass, the cache, and the sampler. Stage 5 adds only
control flow — but almost every bug in a naive implementation is an ordering bug,
not an arithmetic one.

```bash
python scripts/generate.py models/Qwen3-0.6B "The capital of France is" --seed 0
python scripts/bench_generate.py models/Qwen3-0.6B
python -m pytest tests/test_generate.py
```

**Result:** 19 new tests (108 total), and on a 512-token prompt / 64 new tokens,
greedy: **98.3 ms TTFT**, **70.2 tok/s decode** (14.2 ms/token), **1.33 GiB** peak
VRAM — 88% of HuggingFace's decode speed.

---

## 1. The loop

```python
logits = model(prompt_ids, cache=cache)[:, -1]   # prefill, once

for step in range(max_new_tokens):
    next_id = sampler(logits, history=prompt_ids + generated).item()

    if next_id in stop_ids:
        stop_reason = "eos"
        break

    generated.append(next_id)
    emit(decoder.push(next_id))

    if step + 1 == max_new_tokens:
        break

    logits = model([[next_id]], cache=cache)[:, -1]
```

That is the whole stage. Everything below explains why each line is where it is.

---

## 2. Four ordering rules

**Prefill once.** The prompt goes through the model exactly once. Every later
call passes a single token and reads the history from the cache. Passing the
prompt again on every step is the stage-2 quadratic baseline wearing a costume.

**Sample from the last position only.** A `[1, T, V]` forward produces `T`
distributions; only position `T-1` predicts the next token. `logits[:, -1]`
keeps the tensor small and removes a whole class of off-by-one bugs.

**Check EOS before appending or feeding.** The sampled token is not part of the
output until you decide to keep it. Appending first puts EOS in `token_ids`,
pushes it through the decoder, and writes a useless cache entry.

**No forward after the final allowed token.** With `max_new_tokens=5`, the loop
samples five tokens and runs four decode forwards. The fifth token is the
answer; there is nothing left to predict from it.

The loop shape follows from the last two rules:

```python
for step in range(max_new_tokens):   # exactly max_new_tokens samples
    ...
    if step + 1 == max_new_tokens:
        break
    ...                               # at most max_new_tokens - 1 decodes
```

---

## 3. EOS semantics

Qwen3 has **two** end tokens: `151643` (`<|endoftext|>`) and `151645`
(`<|im_end|>`). `Tokenizer.eos_token_ids` already returns both; never hardcode
one. `GenerationConfig.extra_stop_token_ids` adds application-specific stops,
and `ignore_eos=True` disables stopping entirely (useful for benchmarks).

| event | generated ids | decode forwards | `cache.length` |
|---|---|---|---|
| EOS on the first sample | `[]` | 0 | `prompt` |
| 5 tokens, then EOS | 5 | 5 | `prompt + 5` |
| hit `max_new_tokens=5` | 5 | 4 | `prompt + 4` |
| `max_new_tokens=0` | `[]` | 0 | `prompt` |

The asymmetry in the middle rows is the subtle part:

- **EOS stop:** the last generated token *was* fed back, because that forward
  produced the logits from which EOS was sampled. Cache = `prompt + generated`.
- **Length stop:** the last generated token was *not* fed back, because no
  further prediction is needed. Cache = `prompt + generated - 1`.

This is also why `GenerationResult` stores `decode_steps` instead of deriving it
from `new_tokens`. Using `new_tokens - 1` for an EOS-terminated run undercounts
one decode and makes throughput look worse than it is.

---

## 4. Streaming without mojibake

The obvious streaming implementation is wrong:

```python
for token in generated:
    print(tokenizer.decode([token]), end="")   # BUG
```

A token can be a partial UTF-8 byte sequence. Decoded alone it becomes
`U+FFFD` (the replacement character), and the stream is permanently corrupted.
The other naive option — `tokenizer.decode(all_ids)` every step — is O(n²) and
still needs character-level slicing, which breaks on multi-byte text.

`IncrementalDecoder` solves both:

```python
chunk = decoder.push(next_id)   # "" while a UTF-8 character is incomplete
...
tail = decoder.flush()          # emit whatever remains at the end
```

It remembers how many characters were already emitted and only returns the new
suffix. When the decoded text ends in `U+FFFD`, it holds the suffix back until
the next token completes the character.

`generate` exposes this through `on_token`, a callback that receives non-empty
chunks:

```python
result = generate(..., on_token=sys.stdout.write)
```

The CLI writes generated text to **stdout** and stats to **stderr**, so the
output is pipe-friendly.

---

## 5. Metrics that mean what they say

| metric | definition |
|---|---|
| `prefill_s` | time for the prompt forward |
| `ttft_s` | start of prefill → first sampled token (prefill + one sampler call) |
| `itl_s` | mean inter-token latency over the decode forwards |
| `decode_tps` | `1 / itl_s` |
| `decode_s` | `itl_s * decode_steps` (prefill excluded) |

Two measurement traps:

- **GPU work is asynchronous.** Without `torch.cuda.synchronize()` before
  reading the clock, `prefill_s` measures kernel *launch* time and reports
  absurd throughput. `generate` syncs around prefill and relies on the
  sampler's `.item()` for per-token syncs.
- **Sampling adds real time.** Greedy is ~53 µs per call; the full
  `t=0.6, k=20, p=0.95` chain is ~654 µs. Against a 14 ms decode step that is
  ~1–5%, but it belongs in the decode budget, not in prefill.

---

## 6. The CLI

```bash
# default sampling (Qwen3: t=0.6, k=20, p=0.95)
python scripts/generate.py models/Qwen3-0.6B "The capital of France is" --seed 0

# greedy, no streaming, prompt echoed
python scripts/generate.py models/Qwen3-0.6B "def fibonacci(n):" \
    --greedy --no-stream --echo-prompt

# prompt from stdin
echo "Once upon a time" | python scripts/generate.py models/Qwen3-0.6B -
```

| flag | default | note |
|---|---|---|
| `--max-new-tokens` | 128 | |
| `--temperature` | 0.6 | Qwen3's value |
| `--top-k` | 20 | 0 disables |
| `--top-p` | 0.95 | 1.0 disables |
| `--repetition-penalty` | 1.0 | 1.0 disables |
| `--seed` | None | examples use `--seed 0` |
| `--greedy` | off | shorthand for `--temperature 0` |
| `--no-stream` | off | print the whole result at the end |
| `--echo-prompt` | off | include the prompt in stdout |
| `--dtype` / `--device` | bfloat16 / cuda | |

A `Sampler` is a **stream**, not a pure function: reusing one instance across
calls continues its RNG sequence. Construct a fresh sampler per independent run
if a seed should mean "this run starts here."

---

## 7. How we know it's right

`tests/test_generate.py` has 19 tests. The key idea is to script the **sampler**,
not the model: the loop is deterministic, while the model still runs so the
cache path is exercised.

**The real gate**

- Greedy `generate` matches an independently hand-rolled cache loop for 8
  tokens: ids, text, stop reason, decode steps, and cache length.

**Stopping**

- length cap: 5 tokens → 4 decode forwards, cache `prompt + 4`;
- EOS on the first sample: empty output, cache unchanged;
- EOS after a token: neither appended nor fed, cache `prompt + 1`;
- `extra_stop_token_ids`;
- `ignore_eos` runs to the limit;
- `max_new_tokens=0`: empty result, cache at `prompt`.

**Streaming**

- chunks concatenate exactly to `result.text`;
- `"héllo 世界"` streams with no `U+FFFD`;
- the sampler receives `prompt`, then `prompt + generated…` as history.

**Reproducibility and validation**

- two fresh `Sampler(seed=7)` runs produce identical ids and text;
- too-small cache, dtype mismatch, batch ≠ 1, empty prompt, and negative
  `max_new_tokens` all fail loudly — the cache checks happen *before* prefill,
  proven by `cache.length == 0` after the exception.

**CLI**

- `--help` exits 0 without loading the model.

```
tests/test_generate.py   19 passed
full suite              108 passed
```

---

## 8. The traps

| symptom | cause |
|---|---|
| one extra token in the output | EOS appended before the stop check |
| cache is `prompt + max_new` | a forward ran after the final token |
| output starts with the prompt | decoded `prompt + generated` instead of generated only |
| prompt is re-processed every step | cache not passed to the model |
| repetition penalty ignores the prompt | history starts empty instead of `prompt_ids` |
| same seed gives different text | sampler recreated per token, or global RNG used |
| `U+FFFD` while streaming | decoded each token alone |
| prefill tok/s is absurdly high | no CUDA sync before reading the clock |
| decode tok/s is slightly low | used `new_tokens - 1` on an EOS-terminated run |
| last step is slow for nothing | missing the `step + 1 == max_new_tokens` break |
| capacity error mid-run | validation after prefill instead of before |

---

## 9. Cost

Same protocol as stage 3: 512-token prompt, 64 new tokens, bf16, greedy,
1 warmup + 3 measured runs, median.

| | stage 3 (cache, hand loop) | stage 5 (`generate`) | HF baseline |
|---|---|---|---|
| prefill | 5222 tok/s | **5216 tok/s** | 7264 tok/s |
| TTFT (512 tok) | 98 ms | **98.3 ms** | 70.5 ms |
| decode | 71.6 tok/s | **70.2 tok/s** | 80.0 tok/s |
| peak VRAM | 1.33 GiB | **1.33 GiB** | 1.38 GiB |

The loop adds ~2% overhead over the raw stage-3 step: one sampler call and one
host sync per token. Prefill is unchanged, as it should be — `generate` does not
touch the forward pass.

Full nucleus sampling (`t=0.6, k=20, p=0.95`) costs ~654 µs per token from
stage 4, so expect roughly 67 tok/s rather than 70. Reproduce with:

```bash
python scripts/bench_generate.py models/Qwen3-0.6B
python scripts/bench_generate.py models/Qwen3-0.6B \
    --new-tokens 64 --temperature 0.6 --top-k 20 --top-p 0.95 --seed 0
```

---

## 10. What's next

Stage 6 makes the loop serve more than one request. The single-sequence
assumptions are visible in exactly two places: `batch_size=1` in the cache, and
one `history` list shared by the whole loop. Batching replaces both with
per-sequence state and a scheduler.

Deferred until later: stop **strings** (as opposed to token ids), chat templates
(Qwen3 here is a base checkpoint; an instruct checkpoint needs
`apply_chat_template`), KV eviction, and speculative decoding.
