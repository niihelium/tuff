# Architecture

tuff is a set of model-specific decode engines behind one interface, sharing the pieces that are the same
everywhere: GGUF parsing, the tokenizer, quantized GEMV kernels, the expert cache, the CPU expert pool,
speculation and the server.

## Principles

- **Dispatch once, at load.** `tuff_detect_arch()` reads `general.architecture` from the GGUF and binds an
  `engine_vtable_t` ([`include/tuff_vtable.h`](../include/tuff_vtable.h)). A decode step is one indirect
  call; nothing inside it or inside a kernel branches on the model family.
- **Dedicated kernels over generic ones.** If fusing two operations saves a round trip through VRAM, the
  model gets its own kernel, even if it duplicates logic. Kernels are tuned for one target: `sm_86`,
  40 SMs, 4 MiB L2, 384 GB/s.
- **Placement by locality.** Whatever every token touches (dense projections, norms, attention, the output
  head, KV and recurrent state) lives in VRAM. Routed experts — 88 % of a 35B-A3B model — live in pinned
  host RAM and are cached in VRAM per expert.
- **One arithmetic.** An expert computed on the CPU after a cache miss produces the same bits as the GPU
  would have, so outputs do not depend on what happens to be cached
  ([experiment log, entry 95](experiment-log.md)).

## The engine interface

| Method | Purpose |
|---|---|
| `model_load` / `model_free` / `model_print_inspection` | parse the GGUF, classify tensors, print `--inspect` |
| `gpu_prepare` / `gpu_shutdown` | upload resident weights, size the expert cache and KV from free VRAM |
| `engine_init` / `engine_free` / `engine_reset` | per-sequence state: KV, recurrent state, position |
| `engine_set_sampler` | sampling parameters (greedy fast path when temperature is 0) |
| `engine_forward_token` | one decode step |
| `engine_forward_batch` / `engine_rollback` | optional: multi-token verify, bit-identical to n single steps, and rollback, for lossless speculation |
| `engine_prefill` | optional: chunked prompt prefill |

| `general.architecture` | Engine | Models |
|---|---|---|
| `qwen35moe` | `src/engine.c`, `src/gpu/` | Qwen3.6-35B-A3B |
| `qwen4_moe`, `qwen4exp` | `src/qwen4_engine.c`, `src/qwen4_gpu.cu` | Qwen4-35B-A3B |
| `qwen35` | `src/qwen35/qwen35_engine.c`, `qwen35_mk.cu` | Qwen3.5 0.8B and 2B (dense) |
| `lfm2moe`, `lfm2` | `src/lfm25_engine.c`, `src/lfm25_gpu.cu` | LFM2.5-8B-A1B, LFM2.5-24B-A2B (and the dense LFM2.5 models) |
| `inkling2_loop` | `src/inkling2_engine.c`, `src/inkling2_gpu.cu` | Inkling 2 Mini |

## Mixture-of-experts decode

```
 token ─► dense trunk on GPU ─► router (top-k) ─┬─ hit  ─► GPU GEMV from the cached slot ─┐
                                                └─ miss ─► CPU expert pool from pinned RAM ┴─► combine in router order ─► next layer
                                                            └─ background fill of the slot (rate-limited)
```

- **Expert cache** ([`src/tuff_expert_cache.c`](../src/tuff_expert_cache.c)): a pool of fixed-size VRAM slots,
  one expert each. Where CUDA VMM is available the pool is mapped from one reserved address range, so it can
  shrink and regrow without moving the base addresses captured in CUDA graphs; otherwise it falls back to
  `cudaMalloc`. The pinned host store, the staging ring for uploads, the fill queue and the victim scan are
  shared by every MoE engine; each engine keeps its own admission and eviction policy
  ([`src/moe_policy.c`](../src/moe_policy.c): frequency with lazy decay plus lookahead for Qwen).
- **Misses** run on a pool of pinned, spin-waiting CPU workers with AVX2 int8 dot products
  ([`src/tuff_cpu_dot.c`](../src/tuff_cpu_dot.c), [`src/tuff_cpu_pool.c`](../src/tuff_cpu_pool.c)) that emulate
  the GPU's lane arithmetic, so a miss and a hit give identical bits.
- **Fills** are asynchronous and budgeted per token: more fills raise the hit rate but compete with the decode
  path for PCIe, and measured slower.
- Top-k selection is deterministic (descending score, ties to the lowest expert index) and shared
  ([`src/tuff_moe_router.c`](../src/tuff_moe_router.c)); hits and misses are split per token in
  [`src/tuff_moe_dispatch.c`](../src/tuff_moe_dispatch.c), and the experts are summed in router-rank order on the
  GPU whichever device computed them.

## Kernels

- **Quantized GEMV** follows llama.cpp's MMVQ numerics (ported, MIT): `__dp4a` dot products of Q8_0, Q4_K and
  Q6_K weights against Q8_1 activations, with a fused gate+up+SwiGLU epilogue for experts
  ([`src/gpu/mmvq.cuh`](../src/gpu/mmvq.cuh), [`src/gpu/dense_gemv.cu`](../src/gpu/dense_gemv.cu),
  [`src/gpu/moe.cu`](../src/gpu/moe.cu)).
- **Gated DeltaNet** (the linear-attention layers of the Qwen3.5/3.6/4 family): one fused autoregressive kernel
  for L2-norm, gate, recurrent update, per-head RMSNorm and SiLU ([`src/gpu/delta.cu`](../src/gpu/delta.cu)).
- **Attention** with quantized KV (`q8_0` by default) ([`src/gpu/attention.cu`](../src/gpu/attention.cu)).
- **CUDA graphs** capture the per-layer launch sequences of a step ([`src/gpu/graphs.cu`](../src/gpu/graphs.cu)).
- **Dense Qwen3.5** runs a persistent decode megakernel: one cooperative CTA per SM, a `cp.async` weight ring,
  flag-in-data activation handoff ([report](models/qwen35-megakernel-report.md)).
- **Prefill** batches the prompt through GEMM kernels and a grouped MoE path
  ([`src/tuff_prefill_gemm.cu`](../src/tuff_prefill_gemm.cu), [`src/tuff_prefill_moe.cu`](../src/tuff_prefill_moe.cu)).

## Speculation

Every speculative mode is lossless: the verify step is bit-identical to plain decode, so the output equals
`--no-spec` token for token, and the goldens check both. Draft sources: n-gram lookup over the prompt and the
output (the default where it pays), the model's own MTP head, DSpark for Inkling 2, DFlash and an external
llama.cpp drafter. Adaptive policies pick the draft length from the measured cost of a verify step.

## Source map

| Path | What |
|---|---|
| `src/main.c` | CLI |
| `src/qwen35/q35_server.c` | HTTP server, slots, prompt cache; `q35_template.c`, `q35_toolparse.c`, `q35_sample.c` |
| `src/gguf_parser.c`, `src/tokenizer.c`, `src/chat.c` | GGUF, BPE tokenizer, chat formatting |
| `src/tuff_vtable.c` | architecture detection and the vtable registry |
| `src/engine.c`, `src/model.c`, `src/gpu/` | Qwen3.6 MoE engine and its kernels |
| `src/qwen4_*` | Qwen4 MoE engine |
| `src/qwen35/` | dense Qwen3.5 megakernel engine |
| `src/lfm25_*` | LFM2.5 engines |
| `src/inkling2_*` | Inkling 2 Mini engine, DSpark drafter, spec policy |
| `src/tuff_*` | shared: expert cache, CPU pool and dot products, MoE router/dispatch, prefill, VMM |
| `src/sampler.c`, `src/drafter.c` | sampling chain, speculative drafters |
| `tools/` | reference generators, fixture packers, kernel benchmarks |
| `tests/` | gates and unit tests ([verification](verification.md)) |
| `scripts/` | `bench.py`, power-state check, serving and profiling helpers |
