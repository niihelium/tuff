# Building

## Requirements

- Linux x86-64 with AVX2 and FMA3.
- An NVIDIA **Ampere** GPU, compute capability **8.6** (GeForce RTX 30-series, RTX A-series laptop and
  workstation parts). tuff is tuned for 8 GB of VRAM and is developed on an RTX 3070 Laptop (40 SMs,
  384 GB/s).
- CUDA 12.4 or newer, CMake 3.18+, a C11 compiler with OpenMP (GCC 13+).
- A **llama.cpp checkout built with CUDA**. tuff links `libllama` and the ggml libraries (the external
  drafter and the oracle tools use them) and reads its headers.
- System RAM for the experts that do not fit in VRAM: 32 GB for the 35B-A3B models, 64 GB recommended.

## Build

```bash
git clone https://github.com/niihelium/tuff && cd tuff
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CPP_DIR=/path/to/llama.cpp
cmake --build build -j
```

`LLAMA_CPP_DIR` must contain `include/llama.h` and the built shared libraries in `build/bin`; the binaries
get that directory as their RPATH. Configure fails with a clear message if it does not look like a llama.cpp
checkout.

Main targets:

| Target | What |
|---|---|
| `tuff` | CLI: generation, benchmarking, chat, oracle/diagnostic modes |
| `tuff-server` | OpenAI-compatible HTTP server |
| `microbench-gpu`, `bw-sm86` | kernel microbenchmarks and the bandwidth roofline probe |
| `*-test` | unit and component tests ([verification](verification.md#unit-and-component-tests)) |
| `qwen35-llama-ref`, `lfm25-llama-ref`, `qwen35-teacher` | llama.cpp reference helpers for the oracle |

Build only what you need with `--target`, e.g. `cmake --build build -j --target tuff tuff-server`.

## Options

| CMake option | Default | Effect |
|---|---|---|
| `CMAKE_CUDA_ARCHITECTURES` | — | set it to `86` |
| `LLAMA_CPP_DIR` | `/home/nii/src/llama.cpp` | llama.cpp checkout |
| `TUFF_PER_THREAD_STREAM` | `ON` | compile CUDA with `--default-stream per-thread` (needed by graph capture) |
| `TUFF_MODULAR_GPU` | `ON` | the split `src/gpu/` translation units |

Leave `CMAKE_BUILD_TYPE` empty: `CMakeLists.txt` sets the optimization flags, and the goldens were recorded
with them.

## Before measuring

Laptop GPUs throttle hard. Before any benchmark:

```bash
scripts/check_power_state.sh        # AC power, performance profile, uncapped GPU power limit
powerprofilesctl set performance
```
