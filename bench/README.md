# Benchmarks

Every stage records numbers here so progress is measurable, not vibes.

| file | what it is |
|---|---|
| `results/hf_baseline_<model>.json` | stage 0 — HuggingFace reference |
| `results/ours_<stage>_<model>.json` | later stages, same schema where possible |

## Protocol

- Same prompt length, same number of new tokens, same dtype, same device.
- 1 warmup run discarded (CUDA context, cuBLAS autotune, allocator growth).
- 3 measured runs; report **median** (and best, for the roofline gap).
- Always record peak VRAM with `torch.cuda.reset_peak_memory_stats` per run.

## Scoreboard

Fill in as stages land. `decode tok/s` is the number that matters; the ceiling
is `bandwidth / weight_bytes` (161 tok/s for Qwen3-0.6B in bf16 on this GPU).

| stage | decode tok/s | TTFT (512 tok) | peak VRAM | notes |
|---|---|---|---|---|
| 0 — HF baseline | **80.0** | 70.5 ms | 1.38 GiB | reference oracle; 50% of the 161 tok/s roofline |
| 2 — naive forward | **9.3** | 100 ms | 1.42 GiB | no cache; prefill 5112 tok/s; 8.6× slower decode than HF |
| 3 — KV cache | **71.6** | 98 ms | 1.33 GiB | 7.7× faster than stage 2; 90% of HF's decode |
| 5 — generate loop | **70.2** | 98.3 ms | 1.33 GiB | greedy; EOS + streaming; 98% of stage 3, 88% of HF |
| 6 — batching | _tbd_ | _tbd_ | _tbd_ | aggregate tok/s |
| 8 — int4 | _tbd_ | _tbd_ | _tbd_ | quality delta too |
| 9 — compile/graphs | _tbd_ | _tbd_ | _tbd_ | |

**Hardware note (this machine):** these numbers were taken with the GPU at a
healthy memory clock (7001 MHz, ~157 GB/s). The same machine can power-throttle
back to 810 MHz (~15 GB/s), which scales every decode number down by roughly
10×. Run `nvidia-smi --query-gpu=clocks.mem,pstate` and
`scripts/bench_hardware.py` before comparing across sessions; the shape of the
results does not change, only the absolute values.

## Commands

```bash
python scripts/bench_hf.py models/Qwen3-0.6B
python scripts/bench_hf.py models/Qwen3-0.6B --prompt-tokens 1024 --new-tokens 256 --runs 5
python scripts/bench_ours.py models/Qwen3-0.6B             # stage 2, no cache
python scripts/bench_ours.py models/Qwen3-0.6B --cache     # stage 3, KV cache
python scripts/bench_generate.py models/Qwen3-0.6B         # stage 5, end to end (greedy)
python scripts/bench_generate.py models/Qwen3-0.6B \
    --temperature 0.6 --top-k 20 --top-p 0.95 --seed 0      # stage 5, nucleus sampling
```
