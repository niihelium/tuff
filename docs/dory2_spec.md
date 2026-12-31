# Technical Specification: Dory 2.0-4B Runtime in `tuff` (`sm_86`, 8 GB VRAM, 128K–256K Context)

**Target Repository:** `/home/nii/workspace/transcendence/runtime` (`tuff v2`, C++20 / CUDA 17, `sm_86`, Ryzen 9 5900HX AVX2)  
**Source Checkpoint:** `/run/media/nii/pohjola/models/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (`7.7 GiB`, 774 BF16 tensors, 2 shards)  
**Numerical Reference:** `/home/nii/workspace/transcendence/01_plato_key_for_gromov_holes/dory2_torch.py`  
**License / Scope:** OpenMDW-1.1, **English-only**. No NeMo, `fla`, Transformer Engine, or `llama.cpp` dependencies.

---

## 1. Objectives & Non-Goals

### Goals
1. Run `Dory2.0-4B` natively inside `tuff` at `K ∈ {1, 2, 3, 4}` loops from a packed bundle (`.d2p`) with **128K minimum / 256K target context** on a single **RTX 3070 Laptop (`8192 MiB`, `~7.64 GiB` usable, `sm_86`)**.
2. Adopt **Unsloth-Dynamic-style `q4_mix` (`imatrix` calibrated at `K=4`)** as the primary weight pack (`~2.8–3.0 GiB`), keeping `q8_mix` (`~4.4 GiB`) as a secondary high-precision / research option.
3. Extend `tuff`'s existing **HayateQuant Theorem B.16 (`NC`/`LS` scales + Signed-FWHT)** KV pipeline (`src/kernels_gdn_qsa.cu`) from `KV_K8V4` to **`KV_K5V3` (4-bit avg, default)** and **`KV_K4V2` (3-bit avg, for full `256K K=4 per_loop`)**.
4. Expose **zero-overhead research seams** (`src/hooks.h` extension) for:
   - Virtual-state extraction & replacement (`in_{i}`, `h_in`, `l{loop}_{phys}`, `s{loop}`, `out_{phys}`) — supporting `Plato's Key` transfer on the verified open sites (`in_6`, `h_in`, `s_0 .. s_{K-2}`).
   - **Native `out_42` (and `h_in` / `s_i`) Cartridge Injection** — flat binary / SQLite table (`*.d2c`) with `O(1)` prompt tokens.
5. Support fused-kernel **MRC benchmarks** (`Cartridge` vs in-context `RAG-20/40/80/200`) and OpenAI-compatible serving via `tuff-server` with per-request `num_loops` and optional cartridge mounting.

### Non-Goals
- Do **not** alter or regress the existing `Qwen4-35B-A3B` path (`engine.cu`, `pack_format.h`, `tuff` binary). Isolate Dory 2.0 behind `dory2_*` files and a `tuff-dory2` binary (with optional route in `tuff-server`).
- Do **not** use `--use_fast_math` (preserve deterministic FP32 accuracy inside GDP recurrence, `WHT-128`, and norm reductions).
- Do **not** implement `K3/V1` (2-bit avg KV): `hayatequant-repro` shows severe degradation (`17.50–19.53` vs `8.69` PPL on `Qwen3-8B`) and high rotation-seed sensitivity.
- Do **not** block v1 on 2D joint-codebook LUTs: start with **HayateQuant-Scalar** (`WHT-128` + `NC`/`LS` + asymmetric `K5/V3` / `K4/V2`). Add 2D joint codebooks to `K` *only if* 128K–256K multi-needle evals show a material gap vs `FullKV` (on WikiText-2, scalar control with matched rotation + `NC`/`LS` trails 2D-HQ by only `+0.16 PPL`).
- Multi-request continuous batching is out of scope for v1 (batch-1 decode + chunked prefill).

---

## 2. Exact Model Architecture (`config.json` & `model.safetensors.index.json`)

| Parameter | Value | Notes |
|---|---|---|
| `vocab_size` | `131072` | `tie_word_embeddings = false` (`embed_tokens` ≠ `lm_head`) |
| `hidden_size` (`H`) | `3072` | Residual stream width |
| `num_hidden_layers` | `52` | **14 Input** (`0..13`), **24 Shared Recurrent** (`14..37`), **14 Output** (`38..51`) |
| `n_recurrent_loops` (`K`) | `1..4` | Effective depth = `14 + 24*K + 14 ∈ {52, 76, 100, 124}` |
| `layer_types` counts | `23` `linear_attention`, `23` `mlp`, `6` `full_attention` | Full-attention indices: **`[5, 12, 19, 26, 33, 42]`** |
| Positional encoding | **None (NoPE)** | Verified in `dory2_src/layers.py` & `dory2_torch.py` |
| `rms_norm_eps` | `1e-5` | FP32 reduction |
| `max_position_embeddings` | `262144` | Target: **128K min / 256K ideal** via VMM elastic KV |
| **Full Attention** | `24` Q heads, `8` KV heads, `head_dim = 128` | GQA 3:1; `kv_dim = 1024`; no bias |
| **MLP** | `intermediate_size = 12288`, `hidden_act = relu2` | `down(relu(up(x))^2)` — **2 matrices only (no `gate_proj`)** |
| **GDP (`linear_attention`)** | `m = 3` Householder steps, `H_k = 8, d_k = 64` (`512`), `H_v = 96, d_v = 32` (`3072`), `conv_k = 4` | `groups = 12`; `conv_dim = 3*3072 + 4*512 = 11264` |
| **Loop Conditioning** | `cond_dim = 256`, `max_loops = 4`, `adapter_rank = 256` | Layers **`14..51`** only (`0..13` unconditioned) |
| **Loop Seam & State Update** | Global modules, `loop_input_mixing = true` | Applied between recurrent passes |
| Special tokens | `bos = 1`, `eos = 11`, `pad = 11` | `add_bos_token = false` (`tokenizer_config.json`) |

### Complete Tensor Naming Map (774 Tensors)
- **Global (19 tensors):**
  - `model.embed_tokens.weight` `[131072, 3072]`
  - `lm_head.weight` `[131072, 3072]`
  - `model.norm_f.weight` `[3072]`
  - `model.loop_conditioner.mlp.{0,2}.{weight,bias}` (`0`: `[256, 512]`, `2`: `[256, 256]`)
  - `model.loop_seam.entry_norm.weight` `[3072]`
  - `model.loop_seam.{entry_gamma,entry_beta,exit_gate,input_mix}.{weight,bias}` (`[3072, 256]`)
  - `model.state_update.proj.{weight,bias}` (`[3072, 3072]`), `model.state_update.base_alpha_raw` `[3072]`
- **Per-layer (`i ∈ 0..51`):**
  - Common: `model.layers.{i}.norm.weight` `[3072]`
  - If `i >= 14`: `model.layers.{i}.loop_conditioning.{gamma_head,beta_head,gate_head}.{weight,bias}` (`[3072, 256]`), `adapter_gate.{weight,bias}` (`[256, 256]`), `down_proj.weight` (`[256, 3072]`), `up_proj.weight` (`[3072, 256]`)
  - `linear_attention`: `mixer.{z_proj,v_proj,k_proj,q_proj,b_proj,a_proj,out_proj}.weight`, `mixer.conv1d.weight` (`[11264, 1, 4]`), `mixer.dt_bias` (`[96]`), `mixer.A_log` (`[96]`), `mixer.norm.weight` (`[3072]`)
  - `full_attention`: `mixer.{q_proj,k_proj,v_proj,o_proj}.weight` (no biases)
  - `mlp`: `mixer.{up_proj,down_proj}.weight` (no biases)

---

## 3. Exact Mathematical Forward Pass

### 3.1 Loop Conditioning (`conds[0..K]`)
For loop budget `K ∈ {1..4}` and `max_loops = 4`:
- `progress = [(t + 1) / K for t in 0..K-1] + [1.0]` (length `K + 1`)
- `budget[j] = min(K, max_loops) / max_loops`
- `freqs[k] = exp(-log(100.0) * k / (cond_dim / 2))` for `k in 0..127`
- `sinusoidal(v) = [cos(v * freqs * 100.0), sin(v * freqs * 100.0)]` (`[256]`)
- `conds[j] = MLP(concat(sinusoidal(progress[j]), sinusoidal(budget[j])))` (`[256]`)
- Precompute `(1 + gamma_head(c), beta_head(c), adapter_gate(c), 1 + gate_head(c))` once per `(layer 14..51, loop 0..K)` whenever `K` changes (`< 2 MiB` total — removes 190 tiny matmuls/token).

### 3.2 Decoder Layer (`i`)
```text
h = RMSNorm(x, layer[i].norm.weight, 1e-5)
if i >= 14:
    hidden = (1 + gamma_head(c)) * h + beta_head(c)
    hidden = hidden + up_proj(adapter_gate(c) * down_proj(hidden))
    h      = (1 + gate_head(c)) * mixer(hidden)
else:
    h      = mixer(h)
return x + h
```

### 3.3 Full Attention Mixer (`[5, 12, 19, 26, 33, 42]`, NoPE)
Standard causal GQA (`24Q / 8KV`, `head_dim = 128`, `scale = 1/sqrt(128)`).
- Input (`5, 12`) & Output (`42`): **1 KV cache each** (`3` static caches).
- Recurrent (`19, 26, 33`): configurable `--kv-mode`:
  - `per_loop` (**default**): `K` caches/layer (`3 + 3*K = 15` caches at `K=4`).
  - `last_loop` (**memory-saver**, NVIDIA `-1.4 pts` tradeoff): `1` cache/layer (`6` caches total at all `K`).

### 3.4 Gated DeltaProduct (GDP) Mixer (`m = 3` Householder Updates)
For token `t` and input `x_t ∈ R^3072`:
1. Projections: `gate = z_proj(x)` (`3072`), `mixed = cat(v_proj(x) [9216], k_proj(x) [1536], q_proj(x) [512])` (`11264`), `b = b_proj(x)` (`288`), `a = a_proj(x)` (`96`).
2. Causal depthwise `conv1d` (`width = 4`, persistent state `[11264, 3]`) → `SiLU`.
3. Split into `V [3, 96, 32]`, `K [3, 8, 64]`, `Q [8, 64]`.
   - `K`: L2-normalize per `(step, key_head)` (`eps = 1e-6`), repeat-interleave `12×` to `96` heads.
   - `Q`: L2-normalize per `key_head` (`eps = 1e-6`), scale by `64^(-0.5) = 0.125`, repeat-interleave `12×` to `96` heads.
4. Decay & step size (**FP32**):
   - `decay[hv] = exp(-exp(A_log[hv]) * softplus(a[hv] + dt_bias[hv]))`
   - `beta[step, hv] = sigmoid(b[step, hv])`
5. State recurrence (per head `hv ∈ 0..95`, `S[hv] ∈ R^{64 × 32}` in **FP32 registers**):
   ```text
   S *= decay[hv]
   for step in 0..2:
       pred = S^T k[step]                       // [32]
       err  = (v[step] - pred) * beta[step, hv] // [32]
       S   += outer(k[step], err)               // [64, 32]
   out[hv] = S^T q                              // [32]
   ```
   - `S[hv]` is only **`8 KiB`/head** (`8×` smaller than Qwen4's `128×128` GDN state): 1 warp holds the full matrix (`64` FP32 regs/lane, 1 col/lane), **0 spills**.
6. Gated group RMSNorm: `gated = out * SiLU(gate)` (`3072`, 8 groups of `384`, `eps = 1e-5`) × `mixer.norm.weight` → `out_proj`.

### 3.5 Outer Loop Topology (`loop = 0..K-1`)
```text
for i in 0..13:  x = layer[i](x, null);          HOOK(in_{i}, x)
HOOK(h_in, x)
input_h = x;  state = x
for loop in 0..K-1:
    loop_input = state + input_h
    xr = loop_input if loop == 0 else loop_seam.entry(loop_input, input_h, conds[loop])
    for i in 14..37: xr = layer[i](xr, conds[loop]); HOOK(l{loop}_{i}, xr)
    new_state = state_update(state, xr, loop_input)
    state = loop_seam.exit(state, new_state, conds[loop], loop)
    HOOK(s{loop}, state)
h = state
for i in 38..51: h = layer[i](h, conds[K]);      HOOK(out_{i}, h)
logits = lm_head(RMSNorm(h, norm_f.weight, 1e-5))
```
- `loop_seam.entry(li, h_in, c) = (1 + entry_gamma(c)) * RMSNorm(li, entry_norm.weight, 1e-5) + entry_beta(c) + input_mix(c) * h_in`
- `state_update(s, ns, li) = s + sigmoid(proj(li)) * softplus(base_alpha_raw) * (ns - s)`
- `loop_seam.exit(s, ns, c, loop) = s + ((1.0 if loop == 0 else 0.0) + exit_gate(c)) * (ns - s)`

---

## 4. Dynamic Weight Packing (`dory2.d2p`) & Local `imatrix` Calibration

Reuse `TensorDesc`, 128B alignment, and `QType` from `src/pack_format.h` with `D2P_MAGIC = 0x50324459524F4454ULL` (`"TDORY2DP"`).

### Local Calibration (`tools/dory2_imatrix.py`, ~15–30 min on this machine)
- Hardware: `7.7 GiB` BF16 fits `5×` in `61 GiB` RAM; run calibration with partial GPU offload or `INT8` GPU (`dory2_torch.py` already supports `quant_mode="int8"`).
- **Mandatory Dory 2.0 rule:** Collect activation statistics at **`K = 4`** (not `K = 1`!), because errors in the 24 shared recurrent layers amplify across 4 loop passes.
- Corpus: ~200–512 chunks × 1024 tokens (mix of FineWeb/WikiText, code, math/reasoning traces, and long-context QA).

### Weight Presets
| Tensor Group | **`q4_mix` (Primary — 128K–256K)** | `q8_mix` (Research / Ref) |
|---|---|---|
| Norms, `conv1d`, `A_log`, `dt_bias`, `base_alpha_raw`, `loop_conditioner`, `loop_conditioning` heads & biases | `F32` / `BF16` | `F32` / `BF16` |
| `loop_seam.*`, `state_update.proj`, `loop_conditioning.{down,up}_proj`, `gdp.{a_proj,b_proj}` | **`Q8_0`** (`~47 MiB`) | `Q8_0` / `F16` |
| `embed_tokens`, `lm_head` (`131072 × 3072`) | `Q6_K` (`~630 MiB` pair) | `Q8_0` (`~820 MiB` pair) |
| Sensitive trunk layers (top quartile by `K=4` `imatrix`/KLD + `in_5..in_6`, `out_42`) | `Q5_K` / `Q6_K` | `Q8_0` |
| Remaining `mlp.{up,down}`, `attn.{q,k,v,o}`, `gdp.{q,k,v,z,out}_proj` | `Q4_K` | `Q8_0` |
| **Total weight VRAM** | **`~2.8–3.0 GiB`** | **`~4.4 GiB`** |

> **Why keep `q8_mix` too:** In **Exp 6**, `INT8` beat `NF4` on baseline (`0.945` vs `0.934`) and on most matched open-site `Plato's Key` cells (`INT8 − NF4` ranges from `−1.1` to `+8.2 pp`; not uniform). Use `q8_mix` for `Plato's Key` / `Loop-Seam` experiments (`≤ 128K last_loop` or `≤ 64K per_loop`) and **`q4_mix`** as the daily **128K–256K** runtime pack.

---

## 5. KV Cache Strategy: HayateQuant-Scalar (`WHT-128` + Theorem B.16 `NC`/`LS`)

Reuse the warp-shuffle normalized FWHT (7 butterfly stages for `head_dim = 128`) and Theorem B.16 `NC`/`LS` scale quantizers already landed in `src/kernels_gdn_qsa.cu`:
- **Rotation:** Deterministic signed `WHT-128` on Q/K/V (no positional encoding in `Dory 2.0`, so `K` and `Q` rotate cleanly without RoPE conflicts!).
- **Modes (`--kv-quant`):**
  - `f16` (`4.00 KiB/tok/cache`) — numerical parity reference only.
  - `int8` (`~2.13 KiB/tok/cache`) — conservative high-precision mode.
  - `k8v4` (`~1.56 KiB/tok/cache`, 6-bit avg) — already implemented in `tuff`.
  - **`k5v3`** (`~1.13 KiB/tok/cache`, **4-bit avg**, **default for 128K per_loop & 256K last_loop**) — paper/repro WikiText-2 on `Qwen3-8B`: `8.6892` vs `FullKV 8.6885` (`+0.0007 PPL`, virtually lossless!).
  - **`k4v2`** (`~0.88 KiB/tok/cache`, **3-bit avg**, **enables full `256K K=4 per_loop`**) — paper/repro WikiText-2 on `Qwen3-8B`: `8.9876` (scalar control w/ matched rotation + `NC`/`LS`: `9.1484`, vs balanced `K3/V3`: `9.6058`, vs TurboQuant: `9.76–9.89`).

### Verified VRAM Budget on RTX 3070 (`7.64 GiB` usable, `~0.30 GiB` GDP states + workspace)

| Weights | Loop / KV Mode | Caches | Context | KV Quant | KV VRAM | **Total VRAM** | Status |
|---|---|---:|---:|---|---:|---:|---|
| **`q4_mix` (`3.2 GiB`)** | `K=4, per_loop` | `15` | **`128K`** | **`k5v3`** | `2.11 GiB` | **`5.31 GiB`** | ✅ Primary 128K (`~2.3 GiB` headroom) |
| **`q4_mix` (`3.2 GiB`)** | `K=4, last_loop` | `6` | **`256K`** | **`k5v3`** | `1.69 GiB` | **`4.89 GiB`** | ✅ Primary 256K (`~2.7 GiB` headroom) |
| **`q4_mix` (`3.2 GiB`)** | `K=4, per_loop` | `15` | **`256K`** | **`k4v2`** | `3.28 GiB` | **`6.48 GiB`** | ✅ Full 256K `per_loop` (`~1.2 GiB` headroom) |
| `q4_mix` (`3.2 GiB`) | `K=4, per_loop` | `15` | `256K` | `k5v3` | `4.22 GiB` | `7.42 GiB` | ⚠️ Tight (`~0.2 GiB` headroom) |
| `q4_mix` (`3.2 GiB`) | `K=2, per_loop` | `9` | `256K` | `k8v4` | `3.52 GiB` | `6.72 GiB` | ✅ Fits (`~0.9 GiB` headroom) |
| `q8_mix` (`4.7 GiB`) | `K=4, last_loop` | `6` | `256K` | `k5v3` | `1.69 GiB` | `6.39 GiB` | ✅ Research high-precision 256K |
| `q4_mix` (`3.2 GiB`) | `K=4, per_loop` | `15` | `256K` | `k8v4` | `5.86 GiB` | `9.06 GiB` | ❌ OOM (needs `k4v2`, `last_loop`, or VMM spill) |

> **Honest Long-Context Caveat:** Neither `hayatequant-repro` nor the published Japanese summary reports **128K–256K RULER / NIAH** scores (they report `2K`-window WikiText-2 PPL and `4K→128` speed on B200). Because `Dory 2.0` uses **NoPE** + `4×` looped attention, **multi-needle testing at 64K / 128K / 256K is a mandatory P2 gate** before trusting `k4v2` as default.

---

## 6. File Layout & CUDA Kernels

### New Files (Zero changes to `Qwen4` path)
```text
src/dory2_format.h           # D2P magic, constants, layer map, Dory2Tag enum, KV mode enum
src/dory2_kernels.cuh/.cu    # GDP (m=3) prefill/verify/commit, fused relu2+q8_1 MLP,
                             # NoPE GQA + WHT-128 (f16/int8/k8v4/k5v3/k4v2), loop seam/state_update
src/dory2_cartridge.hpp/.cpp # *.d2c binary/SQLite store, word-boundary entity gate, MiniLM router, delta hook
src/dory2_engine.hpp/.cu     # Dory2Engine (init, chunked prefill, CUDA Graph decode, K-switch, hooks)
src/dory2_main.cpp           # CLI `tuff-dory2`
tools/dory2_imatrix.py       # K=4 activation sensitivity / imatrix collector
tools/dory2pack.py           # BF16 safetensors -> dory2.d2p packer (q4_mix / q8_mix)
tests/test_dory2_parity.py   # Numerical parity vs dory2_torch.py + Loop-Seam + 128K/256K needles
```

### Reused Components from `tuff`
- `src/kernels_sm86_dense.cuh`: `dense_gemv`, `dense_gemv_prefill`, `dense_quant_q8_1`, `k_gemv_q8_0_q8_1_smem_t`, `q6_K`/`q4_K` GEMVs.
- `src/kernels_gdn_qsa.cu`: Theorem B.16 `NC`/`LS` quantizer helpers + warp-shuffle FWHT pattern (adapt `256 → 128`, 7 stages) + 0-copy verify/commit architecture.
- `src/vmm_arena.cuh`: `tuff_vrange_t` elastic KV growth up to `262,144` tokens.
- `src/hooks.h`: extend with `Dory2Hooks` (`on_virtual_tag(Dory2Tag, int loop, float *d_h, int T, cudaStream_t, void *ctx)`), templated out in `forward_step<false>`.
- `src/suffix_drafter.hpp`: optional speculative lookup verification (0-copy GDP commit).

### Key Kernel Specs (`src/dory2_kernels.cu`)
1. **`gdp_prefill_fused` (`T ≤ 512`) & `gdp_verify_forward` (`T = 1..12`):**
   - Grid `(96, 1, 1)`, block `32` (1 warp/head). Lane `lane ∈ [0..31]` owns col `v = lane` of `S[64, 32]` (`float s[64]` in registers — **0 spills** verified via `--ptxas-options=-v`).
   - Verify mode keeps live `conv_state` / `ssm_state` **strictly read-only**; `gdp_commit_all` replays only `n_accept` tokens across all GDP instances (`56` at `K=4`) in a single launch.
2. **`dory2_mlp_relu2`:** Fuse `relu2` (`max(0, x)^2`) + `dense_quant_q8_1` between `up_proj` and `down_proj` to eliminate a `12288`-float global roundtrip.
3. **`dory2_attn_nope_gqa_hq`:** Signed `WHT-128` on Q/K/V, Theorem B.16 `NC` (per-head / group for K) and `LS` (for V) scales, packed bit-plane storage for `k5v3` (`5b` K / `3b` V) and `k4v2` (`4b` K / `2b` V). Note: dequantize V once in rotated space after softmax aggregation and run **one** inverse `WHT-128` per head (same trick as `tuff`'s `KV_K8V4`).
4. **Loop Conditioning & Seam Fusions:** Precomputed `(1+gamma, beta, adapter_gate, out_gate)` buffers + fused `dory2_loop_seam_entry`, `dory2_state_update`, `dory2_loop_seam_exit`.
5. **CUDA Graphs (`g_decode[1..4]`):** One whole-model captured decode graph per `K ∈ {1..4}`.

---

## 7. Native Research & Cartridge Interface (`dory2_cartridge.*`)

Implements our verified **Exp 4–8** architecture (**Dory 2.0-4B Layer Dualism**):
- **Open `Plato's Key` seams:** `in_6`, `h_in`, `s_0 .. s_{K-2}` (`pb_grad` predicts transfer at `ρ = +0.758, p = 1.1e-5`; `s_{K-1}` and `out_42` are closed at `0.000`).
- **Causal factual write site:** **`out_42`** (`s=1.0`, `own=0.938–1.000` in both `NF4` and `INT8`, `cross_rel=0.000` on `160/160`, `prose dNLL=+0.0028`).
- `carry_after_think` is not claimed or gated: its prompt contained the correct answer token, so it could not show an edit surviving reasoning.

### Record Format (`*.d2c`, `6,912 B` payload + metadata; optional SQLite B-tree backend)
```cpp
struct D2CartEntry {
    uint32_t entry_id;
    uint32_t target_tid;        // first token ID (multi-token chains via chain_next_id)
    int32_t  chain_next_id;     // -1 = end of answer
    uint16_t inject_tag;        // default: TAG_OUT_42
    float    default_scale;     // default: 1.0f (1.25f for multi-token seq)
    char     entity_utf8[64];   // Stage 1: word-boundary entity gate (O(1) hash/trie)
    _Float16 minilm_key[384];   // Stage 2: 768 B normalized embedding (optional)
    uint16_t delta_bf16[3072];  // Stage 3: 6144 B Gauss-Newton H_E2_jacobian vector
};
```
3-stage orthogonal routing results verified at `N=160` (**Exp 8**):
- `para1_recall = 1.000 (160/160)`, `para2_recall = 0.988 (158/160)`
- `FPR_same_rel = 0.006 (1/160)`, `FPR_cross_rel = 0.000 (0/160)`, `FPR_prose = 0.000`
- Multi-token `seq` (`margin=3.5, scale=1.25`): `14/16 (87.5%)` exact
- SQLite B-tree persistence pattern (from Engramer `ver.0.02`): `open ≈ 7 ms`, `lookup ≈ 14 μs`, `1M facts ≈ 6.9 GB` SSD, zero persistent VRAM.

---

## 8. CLI Interface (`tuff-dory2`)

```bash
# 1) Collect K=4 imatrix & pack q4_mix (primary 128K-256K pack)
python3 tools/dory2_imatrix.py --src /run/media/nii/pohjola/models/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --loops 4 --out dory2_k4.imatrix
python3 tools/dory2pack.py --src /run/media/nii/pohjola/models/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --preset q4_mix --imatrix dory2_k4.imatrix --out /run/media/nii/pohjola/models/nvidia/dory2_4b_q4mix.d2p

# 2) Primary 128K (K=4, per_loop, lossless k5v3)
./build/tuff-dory2 --model dory2_4b_q4mix.d2p --loops 4 --kv-mode per_loop --kv-quant k5v3 -c 131072 -n 256

# 3) Full 256K (K=4, last_loop + k5v3 -> 4.89 GiB; OR per_loop + k4v2 -> 6.48 GiB)
./build/tuff-dory2 --model dory2_4b_q4mix.d2p --loops 4 --kv-mode last_loop --kv-quant k5v3 -c 262144 -n 256
./build/tuff-dory2 --model dory2_4b_q4mix.d2p --loops 4 --kv-mode per_loop  --kv-quant k4v2 -c 262144 -n 256

# 4) Plato's Key extraction / swap
./build/tuff-dory2 --model dory2_4b_q8mix.d2p --loops 2 --dump-tag s0 --prompts-file countries.txt --out s0.bin
./build/tuff-dory2 --model dory2_4b_q8mix.d2p --loops 2 --swap-tag s0 --swap-in z_hat.bin --prompts-file neutral.txt

# 5) Cartridge injection & fused MRC benchmark
./build/tuff-dory2 --model dory2_4b_q4mix.d2p --loops 1 --cartridge facts160.d2c --cart-tag out_42 --cart-scale 1.0 --mrc-bench
```

---

## 9. Phased Implementation Plan & Acceptance Gates

| Phase | Deliverable | Gate (Pass/Fail Criterion) |
|---|---|---|
| **P0 — `imatrix @ K=4` & Packer** | `tools/dory2_imatrix.py`, `tools/dory2pack.py`, `dory2_format.h` | `774/774` tensors mapped, `missing=0`; `q4_mix ≤ 3.1 GiB`, `q8_mix ≤ 4.6 GiB`. |
| **P1 — Core Forward (`K=1..4`, F16 KV)** | `dory2_kernels.cu` (GDP `m=3`, `relu2`, NoPE GQA, seams) + `dory2_engine.cu` | vs `dory2_torch.py` on 20 probes: cos(`h_in`, `s0`, `out_42`) ≥ **`0.995`**, top-1 agreement ≥ **`95%`**, `183`-country acc ≥ **`0.935`** (`q4_mix`) / **`0.940`** (`q8_mix`). `ptxas`: **0 local spills** in GDP kernel. |
| **P2 — `k5v3`/`k4v2`, VMM & 128K–256K Needles** | `WHT-128` + Theorem B.16 `NC`/`LS` (`k8v4`, `k5v3`, `k4v2`), `VMM` arena, CUDA Graphs `g_decode[1..4]`, chunked prefill (`T=512`) | `K=1` decode ≥ **`120 tok/s`**, `K=4` decode ≥ **`45 tok/s`** (`q4_mix`, RTX 3070 8 GB). **Multi-needle (single + 4-needle):** `100%` pass at `64K`, ≥ `95%` at **`128K`** (`k5v3 per_loop`) and **`256K`** (`k5v3 last_loop` & `k4v2 per_loop`); `VRAM ≤ 6.8 GiB`; `compute-sanitizer --tool memcheck` clean. |
| **P3 — Research Hooks & Cartridge** | `Dory2Hooks`, `dory2_cartridge.*`, `--mrc-bench` | Reproduce **Loop-Seam Selectivity** on `q8_mix`: each open site (`in_6`, `h_in`, `s_0..s_{K-2}`) within `±0.03` absolute of its cell in `01_plato_key_for_gromov_holes/results_dory2_int8_loop_seam.csv`; closed sites (`s_{K-1}`, `out_42`) `≤ 0.02`. Note: the reference was measured with PyTorch `INT8`, not `q8_mix`; and **Exp 8** (`own ≥ 0.93`, `cross_rel = 0.000`, fused `RAG-80/200` vs `Cartridge-160` latency/VRAM table). |
| **P4 — Speculative & Server (Optional)** | Self-speculative (`K=1` draft → `K=4` verify) + `SuffixDrafter` + `tuff-server` route | Exact 0-diff `TUFF_EXACT=1` via `gdp_commit_all`; `K=4` speedup ≥ `1.5×`. |

---

## 10. Known Risks & Fallbacks
1. **`k4v2` degradation on NoPE 256K needles:** If `k4v2` fails the 256K `per_loop` needle gate, fall back to **`k5v3` + `last_loop` (`4.89 GiB`)** or add a **2D joint codebook strictly on `K`** (keeping scalar `NC`/`LS` on `V`, checking rotation-seed stability across ≥ 3 seeds).
2. **GDP `m=3` FP32 drift at `128K–256K`:** Keep `S`, `decay`, `beta`, and `L2` norms strictly FP32; forbid `--use_fast_math`; include a long-context copy/recall test at `128K` and `256K`.
3. **Tokenizer mismatch (`add_bos_token = false`):** Verify `tuff_srv` tokenizer wrapper matches `PreTrainedTokenizerFast(tokenizer.json)` bit-identically on 100 prompts (0 mismatches).
4. **Hook overhead:** Template `Dory2Engine::forward_step<bool kWithHooks>` so production serving (`false`) compiles out every hook branch.
5. **Optional `q4_mix` quality floor:** If `q4_mix` drops `> 0.5 pts` vs `BF16` on `183`-country / PPL probes, promote the top 50% (rather than 25%) `K=4`-sensitive matrices to `Q5_K`/`Q6_K` while keeping total weights `≤ 3.3 GiB`.
