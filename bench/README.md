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
| 0 — HF baseline | **62.8** | 99 ms | 1.39 GiB | reference oracle; 48% of the *measured* 132 tok/s ceiling |
| 2 — naive forward | **1.2** | 805 ms | 1.42 GiB | no cache; prefill 636 tok/s; 8.7× slower decode than HF |
| 3 — KV cache | _tbd_ | _tbd_ | _tbd_ | |
| 6 — batching | _tbd_ | _tbd_ | _tbd_ | aggregate tok/s |
| 8 — int4 | _tbd_ | _tbd_ | _tbd_ | quality delta too |
| 9 — compile/graphs | _tbd_ | _tbd_ | _tbd_ | |

**Hardware note (this machine):** measured bandwidth is 157 GB/s vs ~192 GB/s
spec after fixing the laptop thermal profile in BIOS (GPU memory clock now hits
7001 MHz instead of being pinned at 810 MHz). Before the fix the ceiling was 13
tok/s; now it's 132. Re-run `bench_hardware.py` to get the true number before
trusting any conclusion.

## Commands

```bash
python scripts/bench_hf.py models/Qwen3-0.6B
python scripts/bench_hf.py models/Qwen3-0.6B --prompt-tokens 1024 --new-tokens 256 --runs 5
```
