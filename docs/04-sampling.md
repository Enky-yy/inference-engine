# 04 — Sampling: turning logits into text

Stage 4 goal: take the `[1, 151936]` logits from one forward pass and choose the
next token correctly. Greedy is the trivial case; temperature, top-k, top-p and
repetition penalty are the useful ones.

```bash
python -m pytest tests/test_sampler.py
python scripts/sample_demo.py models/Qwen3-0.6B
```

**Result:** 33 tests, every filter matching HuggingFace to machine precision,
the full pipeline matching HF's composition, and a measured cost of **53 µs**
for greedy / **654 µs** for the full filter chain against a 14 ms decode step
(~4.7%).

---

## 1. Logits are not probabilities

The model ends with one real number per vocabulary token:

```
logits:  [ 2.1, 0.4, -1.0, 3.7, ... ]      shape [151936]
```

Softmax turns them into a distribution:

```
p_i = exp(z_i) / Σ exp(z_j)
```

Sampling is one draw from `p`. Greedy is `argmax(z)`. Every filter below is a
way of **reshaping `z` before the draw**.

For "The capital of France is" the raw distribution is already confident:

```
raw softmax
   0.646  ' Paris'
   0.028  ' located'
   0.024  ' the'
   0.016  '...'
   ...
```

The tail still contains 151,931 other tokens. Sampling decides how much of it
to keep.

---

## 2. Temperature

```
z_i / τ   before softmax
```

- `τ < 1` sharpens: the leader gains mass.
- `τ > 1` flattens: the tail gains mass.
- `τ = 0` is not a division; it means greedy.

On the same prompt:

```
raw           Paris 0.646
τ = 0.6       Paris 0.973      <- Qwen3's default
τ = 1.0       Paris 0.646
```

This is why the same model feels deterministic at `τ=0.6` and adventurous at
`τ=1.0`. It is a property of the sampling, not of the weights.

---

## 3. Top-k: a fixed budget

Keep the `k` largest logits, set the rest to `-inf` **before** softmax.

```
k = 20  ->  20 candidates, renormalized
```

Two details:

- **Use a threshold, not an index mask.** HF keeps every token tied with the
  k-th value, so the result can contain slightly more than `k` tokens.
- **`-inf` before softmax.** Zeroing probabilities after softmax and
  renormalizing is a different, biased operation.

Qwen3 uses `top_k=20`.

---

## 4. Top-p: a fixed mass

Keep the smallest set of most-probable tokens whose cumulative probability is
at least `p`, and always keep at least one. The token that **crosses** `p` stays.

```
probs      0.50  0.30  0.10  0.06  0.04
cumsum     0.50  0.80  0.90  0.96  1.00
top_p=0.9  keep  keep  keep  drop  drop
```

The implementation sorts ascending and drops the low tail whose cumulative
mass is `<= 1 - p`. That is exactly HF's boundary.

Top-k and top-p answer different questions:

| filter | budget | behavior |
|---|---|---|
| top-k | fixed count | always 20 candidates, even if the model is unsure |
| top-p | fixed mass | 5 candidates when confident, 500 when unsure |

On the raw distribution above, `top_p=0.95` keeps **143** tokens; `top_k=20`
keeps 20. They compose: top-k first, then top-p inside those 20.

### The confident-prompt surprise

Apply the actual Qwen3 pipeline — `τ=0.6`, then top-k 20, then top-p 0.95 — and
only **one** token survives:

```
Qwen3 defaults: t=0.6 -> top-k 20 -> top-p 0.95
   1.000  ' Paris'
```

Temperature sharpened Paris to 0.973, which is already above 0.95, so top-p
cuts immediately. On a confident prompt the default sampler is effectively
greedy. On an uncertain prompt the same settings keep a dozen candidates. That
is the point of nucleus sampling: the budget adapts to the model's confidence.

---

## 5. Repetition penalty

For every token already in the prompt or generated history:

```
z_i > 0  ->  z_i / penalty
z_i < 0  ->  z_i * penalty
```

Not `z_i - penalty`. Dividing a positive logit and multiplying a negative one
both move the token **down**, regardless of the logit's scale.

Penalize each unique id once, not once per occurrence. Qwen3's
`generation_config.json` does not enable this (`repetition_penalty=1.0`), but it
is the first thing to reach for when a model loops.

---

## 6. Order matters

HF's pipeline, and ours:

```
repetition penalty -> temperature -> top-k -> top-p -> softmax -> draw
```

Two reasons this order is not arbitrary:

- **Repetition penalty sees raw logits.** Applying it after temperature would
  apply a different effective penalty to the same token.
- **Top-k before top-p.** Top-p over 151k tokens and top-p over the top 20 are
  different sets; HF defines the former as the latter.

`Sampler` is the whole pipeline:

```python
scores = apply_repetition_penalty(scores, history, penalty)
if temperature == 0: return scores.argmax(-1, keepdim=True)
scores = apply_temperature(scores, temperature)
scores = top_k_filter(scores, top_k)
scores = top_p_filter(scores, top_p)
probs = softmax(scores, -1)
return multinomial(probs, 1, generator=self.generator)
```

Note that the greedy return happens **after** the repetition penalty. HF applies
logits processors even when `do_sample=False`; greedy with a repetition penalty
should still avoid repeats.

---

## 7. The traps

Every one is covered by a test.

1. **Filter with `-inf` before softmax.** Zeroing probabilities afterwards
   changes the normalization.
2. **Top-p keeps the crossing token.** Dropping the whole nucleus biases toward
   the head.
3. **`top_k=0` means disabled**, not "keep zero tokens".
4. **`temperature=0` means greedy.** Do not divide by zero.
5. **Repetition penalty sign rule.** Divide positive logits, multiply negative
   ones; penalize unique ids once.
6. **Softmax in fp32.** bf16 exponentials lose the comparisons that decide the
   draw.
7. **Do not mutate the caller's logits.** Clone before filtering.
8. **One seeded generator per sampler.** Recreating it per call destroys
   reproducibility; seeding the global RNG inside a library is rude.
9. **Filter on `dim=-1`.** The batch axis is not the vocabulary axis.
10. **The generator's device must match the logits'.** `Sampler` adopts the
    logits' device on the first sampled call, and raises clearly on a mismatch.

---

## 8. How we know it's right

`tests/test_sampler.py` has 33 tests in three tiers.

**Exact HF parity** — the strongest gate:

- `RepetitionPenaltyLogitsProcessor`, including duplicate history ids
- `TemperatureLogitsWarper`
- `TopKLogitsWarper`, including ties at the k-th value and `k > vocab`
- `TopPLogitsWarper` for `p ∈ {0.1, 0.5, 0.9, 0.95, 0.999, 1.0}`
- the **full composition** `penalty -> temperature -> top-k -> top-p`, checked
  both on the support and on empirical frequencies

**Properties:**

- `temperature=0` is exactly `argmax`
- `top_k=1` is exactly greedy
- greedy still applies the repetition penalty
- no draw ever leaves the top-k set or the nucleus
- 4,000 draws match the filtered softmax within 0.03
- the same seed reproduces the same draw sequence
- batch rows use their own distributions
- repetition penalty moves positive and negative logits down

**Real model:**

- greedy sampler matches `argmax` on Qwen3 logits
- seeded `τ=0.6, k=20, p=0.95` sampling is reproducible

```
tests/test_sampler.py   33 passed
full suite              89 passed
```

One testing lesson from this stage: when checking the full pipeline, the
reference and the sampler must receive the **same history**. If the reference
applies a repetition penalty the sampler was not given, the distributions
differ and the "support" test fails for the right reason.

---

## 9. Cost

Sampling is not the bottleneck, but it is not free either. Measured on the
RTX 3050 at vocab 151,936:

| path | time/call |
|---|---|
| greedy | **53 µs** |
| temperature only | **88 µs** |
| `τ=0.6, k=20, p=0.95` | **654 µs** |

The full chain is ~4.7% of a 14 ms decode step. Almost all of it is the
`topk` + full sort over 151k logits; the draw itself is noise. A partial-sort
top-k or a fused sampler is a stage-9 optimization.

---

## 10. What's next

Stage 5 wires the loop:

```
prefill -> sample token -> append -> decode one token -> sample -> ...
```

It adds EOS handling, a token limit, streaming decode, and a CLI. The sampler
does not change — it already returns `[B, 1]` ids and keeps its RNG state, so a
seeded run is reproducible end to end.
