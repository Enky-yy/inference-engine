# inference-engine

A from-scratch LLM inference engine, built stage by stage in PyTorch — every
matmul visible, no HuggingFace modeling code, validated against HF as an oracle.

Target: **Qwen3-0.6B** on a 6 GB laptop GPU (RTX 3050), with Llama-3.2-1B as a
generalization check.

## Quickstart

```bash
python scripts/download_model.py                 # ~1.2 GB into models/Qwen3-0.6B
python scripts/bench_hardware.py                 # what this GPU can really do
python scripts/inspect_model.py models/Qwen3-0.6B # architecture + roofline math
python scripts/bench_hf.py models/Qwen3-0.6B     # the scoreboard we must beat
python scripts/sample_demo.py models/Qwen3-0.6B  # top-k / top-p on real logits
python scripts/generate.py models/Qwen3-0.6B "The capital of France is" --seed 0
python scripts/bench_generate.py models/Qwen3-0.6B # TTFT + decode tok/s
python scripts/bench_batch.py models/Qwen3-0.6B    # batched decode scaling
pytest                                           # full test suite (178 tests)
```

## Why this exists

Most "build an LLM from scratch" projects stop at a forward pass. An inference
*engine* is the rest: KV cache, sampling, batching, paged memory, quantization,
scheduling, serving. This repo builds all of it, in order, with a test that
proves each stage correct.

Read [`docs/00-mental-model.md`](docs/00-mental-model.md) first — it explains
why decode is memory-bandwidth-bound and why that single fact drives the whole
design.

## Progress

| stage | component | status |
|---|---|---|
| 0 | mental model + HF baseline | ✅ |
| 1 | config, checkpoint loader, tokenizer | ✅ |
| 2 | naive forward pass from scratch | ✅ |
| 3 | KV cache | ✅ |
| 4 | sampling | ✅ |
| 5 | generation loop + streaming CLI | ✅ |
| 6 | static → continuous batching | 🚧 6a + 6b done |
| 7 | paged KV cache | ⬜ |
| 8 | int8/int4 quantization | ⬜ |
| 9 | compile, CUDA graphs, Triton, HTTP API | ⬜ |

## Layout

```
docs/     the teaching half — one file per stage
engine/   config.py loader.py tokenizer.py
          ops.py model.py cache.py  (stages 2–3, 6)
          sampler.py  (stage 4)
          generate.py  (stage 5)
          batching.py scheduler.py paged_cache.py quant.py server.py
scripts/  download_model.py inspect_model.py bench_hardware.py
          bench_hf.py bench_ours.py bench_generate.py bench_batch.py
          compare_logits.py sample_demo.py generate.py
tests/    correctness invariants, per-op and end-to-end validation
bench/    result JSON/CSV from every stage
```
