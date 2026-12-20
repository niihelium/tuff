# Qwen3.6-35B-A3B *(Deprecated — 2026-12-20)*

> **Deprecated:** `Qwen3.6-35B-A3B` is deprecated in favor of `Qwen4-35B-A3B`. Local 35B weights have been removed; source code is intentionally kept as dead code while it still compiles, and will be removed if future updates break its build.

| | |
|---|---|
| GGUF | Unsloth `Qwen3.6-35B-A3B-UD-Q4_K_S.gguf` (19.91 GiB, 35.51 B parameters) |
| Architecture | `qwen35moe`: 40 trunk blocks (30 Gated DeltaNet + 10 full attention, every 4th) and an MTP head (`blk.40`); 256 routed experts, top-8, plus a shared expert; vocabulary 248,320; context 262,144 |
| Engine | [`src/engine.c`](../../src/engine.c), [`src/gpu/`](../../src/gpu/) |
| Decode | 74.9 tok/s (default configuration, [how measured](../../README.md#models)) |
| Gates | golden `qwen36` (teacher-forced logits + tokens, with and without speculation), oracle `qwen36` (tokens vs llama-server) |

## Placement

| Where | What | Size |
|---|---|---|
| VRAM, resident | Q8_0 projections (attention q/k/v/o, DeltaNet qkv/gate/out, shared expert), Q6_K output head, F32 norms, router, SSM scalars | 1.92 GiB |
| VRAM, cache | routed experts, one per slot (Q4_K gate/up/down; down is Q6_K on layers 34, 38, 39) | as many slots as free VRAM holds (~2500 × 1.945 MiB at 4k context) |
| VRAM, state | KV for the 10 attention layers (`q8_0` by default) and the DeltaNet recurrent state | KV is small: only 11 of 41 layers carry attention |
| RAM, pinned | all routed experts (17.49 GiB, 88 % of the model) and the Q8_0 token embedding (one-row lookup) | |

## Decode path

Hit → MMVQ from the cached slot on the GPU; miss → AVX2 int8 on 7 pinned CPU workers, with the GPU's exact lane
arithmetic, so hits and misses give identical bits; one background fill per layer per token. The hit rate is
~70 % and barely moves with more slots: the routing is a large rotating working set (the top 25 % of experts
cover 68 % of accesses), so the cache is locality-bound, not capacity-bound. The 30 DeltaNet layers run one fused
recurrent kernel each, captured in CUDA graphs. The three dominant kernels run at ~91 % of the 384 GB/s bus.

## Speculation

`--spec-draft ngram --spec-ngram 3` (n-gram lookup over prompt and output) is the profitable mode; `mtp` uses the
model's own MTP head and measured slower. Both are lossless: verification runs two columns with per-column
arithmetic identical to plain decode and a per-layer expert cache, so both columns see the plain-decode cache
trajectory. The golden gate checks `default` and `--no-spec` against the same tokens.

## Context and KV

KV is `q8_0` by default (`--kv-quant` / `TUFF_KV_QUANT`). Every MiB of KV is a MiB the expert cache does not
get; at full hit-rate slot count the context ceiling is ~9.6k tokens with F32 KV, ~37k with `q8_0` and ~70k with
`q4_0`. Longer contexts trade cache slots for KV. Details in the [roadmap](../roadmap.md#context-length--kv-quantization-the-only-real-vram-lever).

## History

From a 0.39 tok/s CPU-only start: ported MMVQ kernels, the VRAM expert cache, CUDA graphs, a fused DeltaNet
kernel, cache-invariant MoE arithmetic. Each step with its measurement is in the [experiment log](../experiment-log.md).
