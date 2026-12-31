# GREAT UNIFICATION Plan (for `dsh`)

**Goal:** Unify `tuff` (Qwen4-35B-A3B), `tuff-dory2` (Dory 2.0-4B), and upcoming **LFM3 (1.7B)** onto a thin, static/header-first **4-layer engine core** inside `/home/nii/workspace/transcendence/runtime`, so every kernel, quant, prefill, cache, and speculation win automatically benefits every model.

**Baseline:** `main` @ `63ee5bc` (all active `tuff v2` branches already merged & pushed).  
**Legacy rule:** Do **not** touch `legacy/`. Do **not** introduce virtual `Tensor`/`Layer` dispatch graphs (must preserve CUDA Graph capture and 0-spill `sm_86` tuning).

> **Prerequisite before starting:** Decide how to handle the existing uncommitted `dory2_*` WIP (`M CMakeLists.txt`, `src/dory2_*`, `tests/*dory2*`, `tools/dory2*`, `docs/dory2_spec.md`). Commit it as a baseline branch (or copy it into a dedicated worktree) so Phase 1–4 can build and regression-test `tuff-dory2` cleanly alongside `tuff` and `tuff-server`.

---

## Target Layout

```text
src/
├── core/
│   ├── quant/        # QType, block layouts, iq_host_dequant.hpp, Q8_1 quant, dense_gemv (no Q4_*)
│   ├── ops/          # attn_decode (Split-K), gdn_delta (register-state), moe_sm86, rmsnorm/rope/silu/conv1d
│   └── runtime/      # vmm_arena, expert_cache (CacheSpec), cpu_miss_pool (ModelSpec),
│                     # suffix_drafter, draft_policy, graph_doorbell_runner
└── models/
    ├── qwen4/        # config.h + thin qwen4_engine.cu (~300–600 LOC)
    ├── dory2/        # config.h + thin dory2_engine.cu (reuses dense_gemv, gdn_delta, attn_decode, runner)
    └── lfm3/         # skeleton adapter config.h + forward_layer (ShortConv + GQA, plugs into core/)
```

*(Keep thin forwarding headers or staged moves so every phase compiles and passes tests independently.)*

---

## Phase 1 — Decouple `core/quant/` and `ModelSpec` / `CacheSpec` (Highest ROI, Smallest Diff)

**Scope:**
1. Define minimal POD descriptors in `src/core/runtime/model_spec.hpp`:
   - `CacheSpec`: `n_total_layers`, `n_moe_layers`, `n_experts`, `mtp_layer_idx`, `align`, `reserve_mib`.
   - `MoESpec`: `n_embd`, `inter`, `n_experts`, `top_k`, `max_verify_t`, `max_pf_chunk`, `gate/up/down` max block counts.
2. Remove hardcoded `Q4_TOTAL_LAYERS`, `Q4_N_EXPERTS`, `Q4_N_EMBD`, `Q4_INTER` from:
   - `src/expert_cache.cpp` / `.hpp` (accept `CacheSpec` at `open_sized`).
   - `src/cpu_miss_pool.cpp` / `.hpp` (accept `MoESpec`; keep `PfBlk` array sizing safe with `static_assert` or template `<int MaxNb>` so Opt 3 `+25.1%` unpack-once `4×T` prefill automatically works for any MoE!).
3. Move `QType`, block layouts, `iq_host_dequant.hpp`, and parameterized `dense_gemv` (`in_dim`, `out_dim`, `T`) into `core/quant/` (zero `Q4_*` references inside kernels).
4. Migrate `src/dory2_gemv.cu` (17 KB) onto the shared `dense_gemv` / `Q8_1` paths; delete duplicate kernels only after parity passes.

**Phase 1 Gates:**
- `cmake --build build -j4 --target tuff tuff-server tuff-dory2` (0 errors, 0 new warnings).
- `tests/test_cpu_miss_pf.cpp` against real `experts_cpu.q4p`: `0 mismatches`.
- `tests/test_ud35_pack.py`: `ALL PASSED`.
- `tuff` 4,554-tok prompt (`--no-mtp --no-lookup --admit 0 -n 128`): `EXACT_TOKEN_MATCH` vs baseline; prefill within ±2% of `16.0s` (`284 tok/s`).
- `tuff-dory2` parity test (`tests/test_dory2_parity.py`): pass (or document exact max diff if rounding differs).

---

## Phase 2 — Extract `core/ops/` (Cross-Model Kernel Sharing)

**Scope:**
1. **`core/ops/attn_decode.cuh/.cu`:** Generalize `k_qsa_attn_split_shared` + `k_qsa_attn_merge` (`TUFF_SPLIT_K_ATTN=1` default-ON) on template/runtime parameters `(head_dim, n_q_heads, n_kv_heads, n_splits, kv_mode)`.
   - Must preserve existing `sm_86` register/SMEM budgets (`<=48 KB`, `STACK:0`).
   - Reused by Qwen4 QSA, Dory 2 full-attention layers, and LFM3 GQA/SWA layers.
2. **`core/ops/gdn_delta.cuh/.cu`:** Parameterize fused register-state GDN (`k_gdn_state_update_ro` + `k_gdn_conv_l2_batch`, `TUFF_FUSED_GDN`) over `<HK, DK, HV, DV, CONV_K>`.
   - Qwen4 uses its `Q4_SSM_*` instantiation; Dory 2 recurrent layers plug in `D2_GDP_*` (`HK=8, DK=64, HV=96, DV=32, CONV_K=4`).
3. **`core/ops/moe_sm86.cuh/.cu`:** Expose `moe_launch_grouped_hits` parameterized by `MoESpec` (keeping `TUFF_WIDE_T=0/1` default-OFF and `Q2_K` 16-warp `T>6` zero-spill fix intact).
4. **`core/ops/elementwise.cuh/.cu`:** Shared `rmsnorm`, `rope` (configurable base/partial rotary), `silu`, `conv1d` — eliminating duplicates between `kernels_gdn_qsa.cu` and `dory2_kernels.cu`.

**Phase 2 Gates:**
- `cuobjdump --dump-resource-usage`: **`STACK:0 LOCAL:0`** on every hot decode/verify/GDN/attention kernel.
- `tests/test_fused_shexp.cu`: pass bitwise `T=1..12`.
- `tuff` 4,554-tok prompt + 11-domain suite: `EXACT_TOKEN_MATCH` and zero regression vs Phase 1.
- `tuff-dory2` parity + microbench comparison vs pre-unification `dory2_kernels.cu`.

---

## Phase 3 — Extract `core/runtime/` Runner & Doorbell Harness

**Scope:**
1. Move the model-agnostic execution harness out of monolithic `src/engine.cu` (160 KB) into `src/core/runtime/`:
   - Stream/event management (`stream`, `copy_stream`, `ev_router`, `ev_pcie[2]`).
   - CUDA Graph capture/replay wrapper + mapped doorbell (`miss_go`, `done_flag`, `spin_wait`).
   - Speculation loop driver (`DraftPolicy`, `SuffixDrafter`, `verify → commit_verify`).
   - `TUFF_*` env-flag registry (`TUFF_SPLIT_K_ATTN`, `TUFF_FUSED_SHEXP`, `TUFF_WIDE_T`).
2. Keep `src/models/qwen4/` and `src/models/dory2/` as thin orchestration modules calling `core/runtime/` + `core/ops/`.
3. Add a clean `src/models/lfm3/` adapter stub (ShortConv + gated GQA/SWA, matching `docs/roadmap.md#planned-models`) that compiles with `tuff_core` — no duplicated cache/CPU/attention code.

**Phase 3 Gates:**
- `tuff`, `tuff-server`, `tuff-dory2` all link cleanly against `tuff_core` (`libtuff_dory2` no longer carries forked GEMV/attention/GDN kernels).
- `tuff` 4,554-tok prefill + 11-domain suite: `EXACT_TOKEN_MATCH` + AB/BA speed check vs `main@63ee5bc` (`FASTER` or `NOISE`, never `SLOWER`).
- No stray GPU processes, clean `git diff`, single-responsibility commits per phase (each ready for strict read-only review).

---

## Explicit Non-Goals
- Do **not** merge or modify the 10 archived pre-v2 branches (`exp/qwen4-chunked-prefill`, `flow/20261108–20261109-*`, `w2-spec`).
- Do **not** touch `legacy/`.
- Do **not** change numerical rounding / quantization behavior in Qwen4 default path (keep experimental levers behind env flags).
- Do **not** delete existing `dory2_*` tests until the unified build passes them.
