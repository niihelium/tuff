# LFM2.5 MoE (8B-A1B, 24B-A2B)

| | LFM2.5-8B-A1B | LFM2.5-24B-A2B |
|---|---|---|
| GGUF | `LFM2.5-8B-A1B-Q4_K_M.gguf` (4.80 GiB) | `LFM2.5-24B-A2B-Q4_K_M.gguf` (13.53 GiB) |
| Blocks | 24: 18 ShortConv + 6 GQA attention | 40: 30 ShortConv + 10 GQA attention |
| Experts | 32 per layer, top-4, FFN 1,792 | 64 per layer, top-4, FFN 1,536 |
| Placement | whole model in VRAM | trunk in VRAM, ~47 % of the experts cached in VRAM, the rest in pinned RAM |
| Decode | 228.3 tok/s | 45.4 tok/s |

Both: architecture `lfm2moe`, width 2048, 32 query / 8 KV heads of 64, ShortConv window 3, the first two blocks
dense FFN and the rest MoE, vocabulary 128,000, context 128k. Engine: [`src/lfm25_engine.c`](../../src/lfm25_engine.c),
[`src/lfm25_gpu.cu`](../../src/lfm25_gpu.cu); decode speed measured as in the [README](../../README.md#models).

## Decode path

The ShortConv blocks run one fused kernel: input projection, gate, the 3-tap depthwise convolution over a rolling
state, output gate and the Q8_1 requantization for the next GEMV, without a round trip through VRAM. When the
model fits (8B-A1B) the whole forward pass is one CUDA graph. When it does not (24B-A2B), experts go through the
shared VRAM expert cache; a miss is computed on the CPU (`lfm25_cpu_expert.c`), byte-identical to the GPU path for
every miss mask, and admitted to the cache in the background.

Prompts are prefilled in batches of 8 tokens (`--prefill-batch`), byte-identical to token-by-token prefill.

## Speculation

`--spec-draft ngram` with an adaptive draft length up to `--spec-k` (default 4). Verification is a batched forward
pass bit-identical to single steps, with rollback; `tests/verify_lfm25_spec.sh` checks losslessness and that the
rollback path is actually exercised.

## Gates

The strictest in the repo: golden (`lfm25-moe8`, `lfm25-moe`, every cache configuration reproduces the same
logits), the three-stage oracle against llama.cpp and FP64 with locked thresholds, kernel tests for the router and
the expert FFN against llama.cpp fixtures, the CPU-miss path against the all-GPU path, and negative controls that
inject bugs and require the gates to catch them ([verification](../verification.md)). All in one command:
`tests/verify_lfm25_all.sh`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `LFM25_EXPERT_CACHE_MB` | free VRAM − 512 MiB | expert-cache budget |
| `LFM25_CPU_MISS` | on | compute misses on the CPU (off: upload and compute on the GPU) |
| `LFM25_CPU_THREADS` | auto | CPU miss workers |
| `LFM25_CUDA_GRAPH` | on | whole-pass CUDA graph when there is no expert cache |
| `LFM25_SPEC_K` | adaptive | fix the draft length |
| `LFM25_PREFILL_BATCH` | 8 | same as `--prefill-batch` |

The dense LFM2.5 models (1.2B, 2.6B) use the same engine; their code and goldens stay in the tree but they are not
part of the default gates. LFM3 is [planned](../roadmap.md#planned-models).
