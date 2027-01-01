# tuff (v2 — Qwen4-sm86)

Complete rewrite based on [Strata](https://github.com/Niko1221/Strata) design ideas for single-box **Qwen4-35B-A3B (`GSQ-RCO Q3_K + ngram-Q8_0`)** inference on **RTX 3070 Laptop (`sm_86`, 8 GB)** + **Ryzen 9 5900HX (`znver3`, AVX2)**.

> `tuff v2` (formerly `LeanLab`) is now the default runtime at the repository root. The previous multi-model `tuff v1` engine (including LFM / Inkling-2 kernels) is archived under [`legacy/`](legacy/) for reference. Attribution details are in [`ATTRIBUTION.md`](ATTRIBUTION.md).

## Key Features
- **Single-model `.q4p` bundle** (`tools/q4pack.py`):
  - `dense.q4p` (`2.33 GiB`, keeps all 160 trunk `hc_*` projections in native `Q8_0` instead of `BF16` — saves ~302 MiB VRAM).
  - `experts_gpu.q4p` (`12.47 GiB`, planar 128B-aligned SoA with interleaved `[gate_r, up_r]`, avg `1.22 MiB/slot`).
  - `experts_cpu.q4p` (`12.19 GiB`, 64B-aligned raw GGML blocks for `MADV_HUGEPAGE` AVX2 streaming).
- **`open_sized` GPU expert cache**: **3,854–4,018 variable-size slots** (`4.69–4.79 GiB` VRAM) with `STRP` profile seeding (`10,240` pairs), non-blocking pinned staging ring (`8 × 2 MiB`), hysteresis `miss_cnt >= 2`, and `ev_admit_` synchronization.
- **`sm_86` kernels (0 spills)**:
  - Planar `uint4 + lop3 + __dp4a` MoE kernels (`Q3_K` `357.7 GB/s` T=1, `Q2_K`, `Q2_0`, plus raw 16B `Q4_K`/`Q5_K`).
  - `k_gemv_q8_0_q8_1_smem_t` (`325.5 GB/s`), `k_gemv_q6_K_q8_1_smem_t`, `k_gemv_q4_K_f32_smem_t`, and H9-fused HyperConnection kernels (`hc_combine_norm`, `hc_mix_prenorm`).
  - **0-copy GDN speculative verify + single-launch `gdn_commit_all`**.
  - **Elastic VMM KV cache** (`int8` & `k8v4` Signed-FWHT-256 with HayateQuant `NC`/`LS` scales) + QSA sparse attention.
- **Whole-model verify CUDA Graph (`g_verify[T]`) + mapped zero-copy doorbell** with GPU→CPU `block_q8_K` D2H (`32 KiB → 9.1 KiB`).
- **Zen 3 AVX2 CPU miss pool** (`src/cpu_miss_pool.cpp`) + dedicated pinned PLE n-gram thread on core 15.
- **Adaptive `Dec7 MTP` + `SuffixDrafter` (`lookup=3`, `T<=12`)** (`src/draft_policy.cpp`, `src/suffix_drafter.cpp`, default `--mtp-margin 2.5`; opt-in `--pin-mtp`).
- **OpenAI-compatible HTTP server (`tuff-server`)**: `/health`, `/v1/models`, `/props`, `/tokenize`, `/detokenize`, `/apply-template`, `/v1/completions`, `/v1/chat/completions` (SSE streaming, `tools`/`tool_calls`, `reasoning_content`, sampling fallback, exact GDN+QSA prefix KV reuse).
- **Zero-overhead `src/hooks.h`** seam for research hooks.

## Layout
- `src/` — `tuff_core` engine, CLI (`main.cpp`), HTTP server (`server_main.cpp`), standalone C server helpers (`src/srv/`).
- `tests/` — prompt suites (`prompts_11_domain.txt`, etc.).
- `tools/` — `q4pack.py` packer.
- `legacy/` — archived `tuff v1` (LFM / Inkling-2 / old Qwen kernels).

## Build
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

## Run CLI & Server
```bash
# CLI benchmark
./build/tuff --spec 3 --mtp-margin 2.5 --threads 16 --admit 1 \
  -n 128 -c 8192 --prompts-file tests/prompts_11_domain.txt

# OpenAI-compatible HTTP server
./build/tuff-server --port 8089 -c 32768 --spec 3
```

### DFlash-2 drafter (opt-in)
`--draft-model PACK` (or `TUFF_DFLASH2=PACK`; `TUFF_DFLASH2=0` turns it off) replaces the MTP drafter with a DF2P v1 pack
of `RadixArk/Qwen4-35B-A3B-Dflash2`. Suffix lookup still goes first. `--spec` then allows 0..7 drafts (default 7;
4 and 6 are rounded down to 3 and 5, because the verify windows are 1, 2, 3, 4, 6 and 8, plus 12 for lookup only),
`--draft-conf P` (default 0.35) stops a draft once the product of its probabilities falls below P, and `--draft-vocab FILE`
scores a list of int32 token ids instead of the first `--mtp-vocab` rows (about 170 MiB more VRAM). The drafter takes about 176 expert slots on an 8 GB card.

## Pack
```bash
python3 tools/q4pack.py \
  --shard1 /path/to/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --ple    /path/to/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --out    /path/to/leanlab_qwen4_q3k
```

## Benchmarks (RTX 3070 Laptop 8 GB, 11-domain suite, 128 tok)
- **Phase 1.7 (`--no-lookup`)**: `21.243 s` total (`66.94 agg`, `pf=2.935 s`, `77.07 agg DEC`) vs Strata `17.045 s` (`82.60 agg`).
- **Deterministic `--admit 0` 11-domain (`m=2.5`)**: `64.23 → 71.66 agg DEC` (`+11.6%`).
- **Verbatim code-copy (`lookup + policy T<=12`)**: `72.79 → 128.72 tok/s` (`+77%`).
