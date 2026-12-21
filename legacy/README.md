# tuff

**A local inference engine for 8 GB Ampere GPUs.** tuff runs 35B-parameter mixture-of-experts models and small
dense models on an NVIDIA RTX 30-series laptop or desktop GPU (`sm_86`): whatever every token touches stays in
VRAM, the routed experts live in system RAM and are cached in VRAM one expert at a time, and a cache miss is
computed on the CPU with the same arithmetic as the GPU, so the output never depends on what happens to be
cached. One binary, one OpenAI-compatible server, every model behind the same interface.

- **Built for one GPU.** Kernels, launch shapes and memory plans are tuned for Ampere `sm_86` with 8 GB of VRAM;
  there are no code paths for other architectures.
- **Exact.** Speculative decoding is lossless (output equals plain decode token for token), every model has
  byte-identical goldens, and every model is gated against llama.cpp ([verification](docs/verification.md)).
- **Measured.** Every speed claim is a paired, order-balanced A/B on a machine in a verified power state
  ([performance](docs/performance.md)).

## Models

| Model | Type | GGUF | Decode, tok/s | Speculation | Page |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | MoE, 35B / 3B active | `UD-Q4_K_S` | 74.9 | n-gram, MTP | [qwen36](docs/models/qwen36-35b-a3b.md) |
| Qwen4-35B-A3B | MoE, 35B / 3B active | `UD-Q4_K_XL` | 24.3 | MTP | [qwen4](docs/models/qwen4-35b-a3b.md) |
| Qwen3.5-0.8B | dense | `Q8_0` | 318.7 | — | [qwen35-dense](docs/models/qwen35-dense.md) |
| Qwen3.5-2B | dense | `Q8_0` | 142.4 | — | [qwen35-dense](docs/models/qwen35-dense.md) |
| LFM2.5-8B-A1B | MoE, 8B / 1B active | `Q4_K_M` | 228.3 | n-gram | [lfm25-moe](docs/models/lfm25-moe.md) |
| LFM2.5-24B-A2B | MoE, 24B / 2B active | `Q4_K_M` | 45.4 | n-gram | [lfm25-moe](docs/models/lfm25-moe.md) |
| Inkling 2 Mini | looped MoE | `UD-Q4_K_XL` | 38.5 | DSpark | [inkling2](docs/models/inkling2.md) |
| LFM3-1.7B | dense | — | planned | — | [roadmap](docs/roadmap.md#planned-models) |

Decode speed: RTX 3070 Laptop (8 GB, 384 GB/s), Ryzen 9 5900HX, 64 GB DDR4-3200, greedy, default
configuration, geometric mean over the seven-prompt corpus, measured 2026-12-08 with `scripts/bench.py`
([reference machine](docs/performance.md#reference-machine)).

## Requirements

- Linux x86-64 with AVX2.
- An NVIDIA Ampere GPU with compute capability 8.6 (RTX 30-series) and 8 GB of VRAM or more.
- CUDA 12.4+, CMake 3.18+, GCC 13+ with OpenMP.
- A llama.cpp checkout built with CUDA (tuff links `libllama` for the external drafter and the oracle tools).
- System RAM for the experts: 32 GB for the 35B models, 64 GB recommended.

## Quick start

```bash
git clone https://github.com/niihelium/tuff && cd tuff
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CPP_DIR=/path/to/llama.cpp
cmake --build build -j

build/tuff --model Qwen3.6-35B-A3B-UD-Q4_K_S.gguf --prompt "Explain the Casimir effect." -n 256
build/tuff --model Qwen3.6-35B-A3B-UD-Q4_K_S.gguf --chat
build/tuff-server --model Qwen3.6-35B-A3B-UD-Q4_K_S.gguf --port 8080      # OpenAI-compatible API
```

On a laptop, set the `performance` power profile first; `scripts/check_power_state.sh` tells you what is
throttling.

## Documentation

- **Use:** [building](docs/building.md), [running and the server](docs/running.md).
- **Models:** [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md),
  [dense Qwen3.5](docs/models/qwen35-dense.md), [LFM2.5 MoE](docs/models/lfm25-moe.md),
  [Inkling 2 Mini](docs/models/inkling2.md).
- **Internals:** [architecture](docs/architecture.md), [performance](docs/performance.md),
  [verification](docs/verification.md).
- **Project:** [roadmap and hypothesis ledger](docs/roadmap.md), [experiment log](docs/experiment-log.md),
  [contributing](CONTRIBUTING.md).

## Credits

tuff ports kernels and numerics from [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT), the dense
Qwen3.5 megakernel structure from [samuelreeder/qwen3.5-0.8b](https://github.com/samuelreeder/qwen3.5-0.8b) (MIT),
and borrows ideas from [colibri](https://github.com/JustVugg/colibri), [Strata](https://github.com/Niko1221/Strata)
and [Basalt](https://github.com/jesdga95/basalt). What came from where, file by file: [ATTRIBUTION.md](ATTRIBUTION.md).

Models: [Qwen](https://huggingface.co/Qwen), [Liquid AI](https://huggingface.co/LiquidAI), Thinking Machines Lab
(Inkling 2 Mini), and [Unsloth](https://huggingface.co/unsloth)'s GGUFs.

## License

[MIT](LICENSE). Ported code keeps its original license; see [ATTRIBUTION.md](ATTRIBUTION.md).
