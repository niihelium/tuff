# Qwen4-35B-A3B

| | |
|---|---|
| GGUF | Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL` (two-part GGUF) |
| Architecture | `qwen4exp` (also `qwen4_moe`): 40 blocks of the Qwen3.6 hybrid trunk (Gated DeltaNet + full attention on every 4th layer), width 2048, HyperConnections (4 streams), per-layer embeddings (PLE, 16 heads), 256 routed experts top-8 plus a shared expert, NextN MTP head; vocabulary 248,320 |
| Engine | [`src/qwen4_engine.c`](../../src/qwen4_engine.c), [`src/qwen4_gpu.cu`](../../src/qwen4_gpu.cu), CPU misses in [`src/qwen4_cpu_expert.c`](../../src/qwen4_cpu_expert.c) |
| Decode | 24.3 tok/s (default configuration, [how measured](../../README.md#models)) |
| Gates | golden `qwen4` (greedy tokens, default and MTP), oracle `qwen4` (tokens vs llama-server) |

## Placement and decode

The trunk (~2.35 GiB: attention, DeltaNet, HyperConnection and PLE weights, shared expert, output head) is
resident in VRAM; routed experts live in pinned RAM and go through the shared VRAM expert cache, with misses
computed on the CPU pool in AVX2, as for [Qwen3.6](qwen36-35b-a3b.md). The engine has a batched forward (up to
1024 tokens) used for prefill and for speculative verification, with rollback; the batched CPU-miss path
deduplicates experts shared across the tokens of a batch.

## Speculation

The NextN MTP head drafts; verification is the batched forward, bit-identical to single steps. The golden gate
checks the MTP configuration against the same tokens as plain decode.
