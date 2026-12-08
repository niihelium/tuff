# Performance

## Reference machine

All numbers in these docs come from one machine unless stated otherwise:

| | |
|---|---|
| GPU | GeForce RTX 3070 Laptop — Ampere GA104, `sm_86`, 40 SMs, 8 GB GDDR6, 256-bit, **384 GB/s** peak, 4 MiB L2 |
| CPU | Ryzen 9 5900HX — Zen 3, 8 cores / 16 threads, AVX2 + FMA3, 16 MiB L3 |
| RAM | 64 GB DDR4-3200 dual channel, ~45–50 GB/s |
| Link | PCIe Gen3 x8 to the GPU |

## Where the time goes

Batch-1 decode is a memory-streaming problem. For a mixture-of-experts model with a VRAM expert cache:

```
T_token ≈ bytes_dense / B_gpu  +  H · bytes_routed / B_gpu  +  (1 − H) · bytes_routed / B_cpu  +  T_launch
```

with `B_gpu` ≈ 330 GB/s sustained, `B_cpu` ≈ 40 GB/s for the AVX2 miss workers and `H` the cache hit rate.
On Qwen3.6-35B-A3B the three dominant kernels already run at ~91 % of the bus, so the single-token path sits at
the practical GEMV ceiling; the remaining levers are the hit rate (bounded by locality, not capacity: the routing
is a large rotating working set) and the host-side tail between kernels.

## Tools

| Tool | Use |
|---|---|
| `scripts/bench.py` | the only way to claim a speed change: paired, order-randomized A/B with a 95 % interval ([verification](verification.md#ab-scriptsbenchpy)) |
| `TUFF_PROFILE=1` | per-stage decode timers: delta layers, attention, experts, cache sync |
| `TUFF_TRACE=1` | CUPTI trace of every kernel: time, count, registers, grid, shared memory |
| `TUFF_TIMING=1` | wall time per phase (load, prefill, decode) |
| `build/microbench-gpu` | isolated kernels in tight loops: RMSNorm, MMVQ, batched MoE GEMV, attention, DeltaNet |
| `build/bw-sm86` | bandwidth roofline: plain loads, `cp.async` ring, `evict_first` |
| `scripts/generate_flamegraph.py` | CPU flame graph of a run |

```bash
scripts/check_power_state.sh
TUFF_PROFILE=1 build/tuff --model model.gguf --prompt "Hello" -n 128
TUFF_TRACE=1   build/tuff --model model.gguf --prompt "Hello" -n 32 --warmup 8 --runs 1
```

## Rules that keep numbers honest

- **Power state first.** On battery or in a balanced profile the same binary measures a third of its AC speed,
  and the profile's shape changes. `bench.py` refuses to run unless `scripts/check_power_state.sh` passes.
- **Pair and balance.** A laptop drifts 0.6–0.8 %/min as it heats; whichever arm runs second loses. Compare two
  builds in one interleaved run, never against a recorded number.
- **Same build for gate and benchmark.** Flags, environment and configuration identical.
- **Small wins need more rounds.** Under 2 % is noise until it survives four order-balanced rounds; over 5 % is
  provisional until a second run confirms it.

## Ampere practices that paid off

- Size grids in multiples of the 40 SMs; fewer than 40 blocks idles part of the GPU.
- Put `__launch_bounds__` on hot kernels and watch registers in the trace: the DeltaNet kernel once hit the
  255-register limit and spilled to local memory.
- Launch all active experts of a layer as one 2-D grid instead of one launch per expert.
- 128-bit loads and warp-shuffle reductions over shared-memory reductions.
- Capture static launch sequences in CUDA graphs; a decode step is otherwise dominated by launch overhead.

## What did not pay

Recorded with their measurements in the [experiment log](experiment-log.md) and the
[roadmap's hypothesis ledger](roadmap.md#hypothesis-ledger): tensor cores for batch-1 GEMV (tiles need 8–16 rows),
L2 persistence windows (4 MiB against a multi-GB stream per token), `--use_fast_math`, more expert slots than
the default (hit rate is locality-bound), a GPU-side top-k for Qwen, a quantized Q8_0 router (−5.3 %), and
more than one background fill per step (PCIe contention).
