# tuff v2 (LeanLab / Qwen4-sm86)

Complete rewrite based on [Strata](https://github.com/Niko1221/Strata) design ideas for single-box **Qwen4-35B-A3B (`GSQ-RCO Q3_K + ngram-Q8_0`)** inference on **RTX 3070 Laptop (`sm_86`, 8 GB)** + **Ryzen 9 5900HX (`znver3`, AVX2)**.

> Note: this directory contains the `tuff v2` engine (originally prototyped as `LeanLab`). Architecture, `STRP` expert profile format, `Dec7 MTP` multi-step chaining, `Q4`-class packed layout, and mapped doorbell verification ideas are informed by Strata; see [`../ATTRIBUTION.md`](../ATTRIBUTION.md).

## Key Features
- **Single-model `.q4p` bundle** (`tools/q4pack.py`):
  - `dense.q4p` (`2.33 GiB`, keeps all 160 trunk `hc_*` projections in native `Q8_0` instead of `BF16` — saves ~302 MiB VRAM).
  - `experts_gpu.q4p` (`12.47 GiB`, planar 128B-aligned SoA with interleaved `[gate_r, up_r]`, avg `1.22 MiB/slot`).
  - `experts_cpu.q4p` (`12.19 GiB`, 64B-aligned raw GGML blocks for `MADV_HUGEPAGE` AVX2 streaming).
- **`open_sized` GPU expert cache**: **3,977–4,018 variable-size slots** (`4.77 GiB` VRAM) with `STRP` profile seeding (`10,240` pairs), non-blocking pinned staging ring (`8 × 2 MiB`), hysteresis `miss_cnt >= 2`, and `ev_admit_` synchronization.
- **`sm_86` kernels (0 spills)**:
  - Planar `uint4 + lop3 + __dp4a` MoE kernels (`Q3_K` `357.7 GB/s` T=1, `Q2_K`, `Q2_0`, plus raw 16B `Q4_K`/`Q5_K`).
  - `k_gemv_q8_0_q8_1_smem_t` (`325.5 GB/s`, +35% with zero repack), `k_gemv_q6_K_q8_1_smem_t` (`43 LDG → 6 __ldcs` XOR-swizzled), `k_gemv_q4_K_f32_smem_t`, and `float4` HyperConnection kernels.
  - **0-copy GDN speculative verify + single-launch `gdn_commit_all`**.
  - **Elastic VMM KV cache** (`int8` & `k8v4` Signed-FWHT-256 with HayateQuant `NC`/`LS` scales) + QSA sparse attention.
- **Whole-model verify CUDA Graph (`g_verify[T]`) + mapped zero-copy doorbell**: all 40 layers + head + argmax in 1 `cudaGraphLaunch` with 3-way overlap (`shexp || grouped_hits || cpu_miss`).
- **Zen 3 AVX2 `1×T=4` CPU miss pool** (`cpu_miss_pool.cpp`) + dedicated pinned PLE n-gram thread on core 15.
- **Adaptive `Dec7 MTP` drafting** (`mtp_vocab=96000`, prompt KV warm-up in `prefill()`, `--mtp-margin 2.5` early-stop via `dense_argmax_margin`).
- **Zero-overhead `src/hooks.h`** seam for research hooks.

## Build
```bash
cmake -S v2 -B v2/build -DCMAKE_BUILD_TYPE=Release
cmake --build v2/build -j$(nproc)
```

## Pack & Run
```bash
python3 v2/tools/q4pack.py \
  --shard1 /path/to/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --ple    /path/to/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --out    /path/to/leanlab_qwen4_q3k

./v2/build/leanlab --spec 3 --mtp-margin 2.5 --threads 16 --admit 1 \
  -n 128 -c 8192 --prompts-file v2/tests/prompts_11_domain.txt
```

## Phase 1.5 Benchmark (RTX 3070 Laptop 8 GB, 11-domain suite, 128 tok)
- **Exact greedy parity** vs `tuff` v1 (32/32) and `--no-doorbell` vs `doorbell` `spec=0/3`.
- **7 non-code domains** (`casimir_*`, `fastapi`, `armenia`, `dorian_gray`, `biochem`, `antitrust`): **`77.29 dec tok/s`** mean vs Strata `--spec 4` **`75.58 tok/s`** (`+2.3%`).
- **All 11 domains**: **`78.66 agg dec tok/s`** (`17.91 s` decode; `pf=3.51 s` pending Phase 2 chunked prefill) vs Strata `82.60 agg` (`17.05 s` total).
