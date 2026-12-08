# Inkling 2 Mini

| | |
|---|---|
| GGUF | Unsloth `Inkling-2-Mini-UD-Q4_K_XL.gguf`; DSpark drafter `dspark-Inkling-2-Mini-Q8_0.gguf` |
| Architecture | `inkling2_loop`: 24 physical layers (20 sliding-window, 4 global) with a looped core — layers 6–17 run 3 times, 48 layer visits per token; width 2304, 24 query / 8 KV heads of 128, relative-position bias, short convolutions (window 4), block attention residuals; 128 experts top-8 (NVFP4 on 20 layers, Q8_0 on 4); vocabulary 201,024; context 1M (sliding window 1024) |
| Engine | [`src/inkling2_engine.c`](../../src/inkling2_engine.c), [`src/inkling2_gpu.cu`](../../src/inkling2_gpu.cu), drafter [`src/inkling2_dspark.cu`](../../src/inkling2_dspark.cu) |
| Decode | 38.5 tok/s (default configuration, [how measured](../../README.md#models)) |
| Gates | golden `inkling2` (greedy tokens with and without the drafter), oracle `inkling2` (tokens vs llama-server), `inkling2-kvq-test` |

## Placement

| Where | What | Size |
|---|---|---|
| VRAM, resident | dense weights: attention, short convolutions, norms, relative-position tables, output head | 1.27 GiB |
| VRAM, cache | experts in two tiers (NVFP4 and Q8_0 slot pools), sized from free VRAM | |
| VRAM, state | 48 KV slots: 40 sliding-window (F16) and 8 global; global KV can be quantized | |
| RAM, pinned | all experts (15.1 GiB) and the token embedding (0.47 GiB, one-row lookup) | |

## Decode path

Each of the 48 visits is one layer pass; the visits are captured in CUDA graphs whose device-side parameters
(position, loop state) are updated once per token, so the graphs stay valid. Expert misses run on the CPU
(AVX2, NVFP4 and Q8_0 kernels, [`src/inkling2_cpu_expert.c`](../../src/inkling2_cpu_expert.c)), deduplicated across
the columns of a verify batch. Global KV is backed by CUDA VMM and grows in 2 MiB granules for contexts beyond
8k, up to 262,144 tokens.

## Speculation

The DSpark drafter (a 3-layer Q8_0 model) proposes tokens; an adaptive policy picks the draft length from the
measured cost of verification ([`src/inkling2_spec_policy.c`](../../src/inkling2_spec_policy.c)). Verification is
lossless and the golden gate checks it against the no-drafter tokens.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `INKLING2_KV_TYPE` | `f16` | global KV: `f16`, `q8`, or `k8v4` (WHT-rotated quantized) |
| `INKLING2_MAX_GLOBAL_CTX` | 4096 | global-KV capacity, up to 262,144 |
| `INKLING2_KV_GROW` | auto | grow global KV on demand (on for contexts > 8192) |
| `INKLING2_SPEC_K` | adaptive | fix the draft length |
| `INKLING2_CPU_THREADS` | auto | CPU miss workers |
| `INKLING2_NO_GRAPHS` | off | disable CUDA graphs (debugging) |
