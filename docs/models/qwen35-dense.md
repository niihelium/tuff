# Qwen3.5 dense (0.8B, 2B)

| | Qwen3.5-0.8B | Qwen3.5-2B |
|---|---|---|
| GGUF | `Qwen3.5-0.8B-Q8_0.gguf` | `Qwen3.5-2B-Q8_0.gguf` |
| Shape (hidden / FFN) | 1024 / 3584 | 2048 / 6144 |
| Decode, batch 1 | 318.7 tok/s | 142.4 tok/s |

Architecture `qwen35`: the Qwen3.6 trunk (Gated DeltaNet and gated full-attention layers, 3 : 1) with a dense MLP
instead of experts. Both models fit in VRAM entirely. Engine: [`src/qwen35/`](../../src/qwen35/); decode speed
measured as in the [README](../../README.md#models).

## The megakernel

Batch-1 decode is one persistent kernel ([`qwen35_mk.cu`](../../src/qwen35/qwen35_mk.cu)), a C/CUDA port of the
sm_120 [qwen3.5-0.8b](https://github.com/samuelreeder/qwen3.5-0.8b) megakernel to Ampere:

- one cooperative CTA per SM (40 on the RTX 3070 Laptop), the whole forward pass inside one launch;
- weights streamed through a 32-lane `cp.async` 16-byte ring in shared memory with `mbarrier` handshakes, Q8_0
  scales kept as the GGUF's exact fp16;
- activations handed between CTAs flag-in-data (`(epoch << 32) | fp32` with relaxed loads and stores), without
  grid-wide barriers;
- the DeltaNet recurrence split into `[head][value slice]` tasks, attention split-K with a deterministic merge,
  and the LM head's argmax reduced inside the kernel;
- both shapes are template instantiations, chosen once at load.

On the 0.8B model it reaches ~80 % of the measured 373 GB/s roofline, on the 2B ~86 %.

## Batched decode and the server

`decode_batch_kernel<HID, INTER, BT>` decodes 2–32 sequences per launch, reading each weight row once for all of
them. It is bitwise batch-invariant: a sequence decodes to the same bits alone or in a batch. This is the only
engine with multi-slot serving: `tuff-server -np N` runs continuous batching with an exact-prefix prompt cache,
the Qwen3.5 chat template, tool-call and reasoning parsing, sampling and logprobs ([running](../running.md#server)).

## Gates

Golden `qwen35-0.8b`, `qwen35-2b` (greedy tokens, two prompts); oracle G2 (exact 32-token greedy prefix vs
llama.cpp on six chat-templated prompts, divergence allowed only at llama.cpp's own near-ties). The server has
its own gates G1–G12 under [`tests/qwen35/`](../../tests/qwen35/): logits vs an independent fp32 reference,
determinism, batch invariance, template and tool-parser fixtures, logprobs, an end-to-end agent run, robustness.

The full design, every gate result, the measurements and the targets the kernel does not meet are in the
[megakernel report](qwen35-megakernel-report.md).
