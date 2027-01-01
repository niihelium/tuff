# Roadmap

> **Strategic Principle (2027-01-02):** **TUFF** is our research testbed for **exotic/experimental architectures** (e.g. `Dory 2`, `LFM3`, weight-space programming / runtime LoRA & task-vector injections, novel lossless kernels). If an upstream runtime (e.g. `Strata`) already delivers **80–90%** of peak performance on a mainstream model, **use upstream directly** (and backport clean wins) instead of spending time duplicating optimization work. Spend engineering time on research.

What to build and test next, ordered by priority from the dual read-only audits (`TUFF main@6865f11` vs `Strata v0.2.48 / 0ad1f3d24`, RTX 3070 Laptop `sm_86` 8 GB + Ryzen 9 5900HX Zen 3). Measured history lives in the [experiment log](experiment-log.md); model notes live in the [README](../README.md#models).

## Completed feature set (`main @ 6865f11`)

TUFF v2 already ships the unified static core (**GREAT UNIFICATION Phases 1–3**: `src/core/quant/block_layouts.cuh`, `src/core/runtime/{model_spec.hpp,env_flags.hpp,graph_doorbell.cuh}`, `src/core/ops/{elementwise,attn_decode,gdn_delta,moe_sm86}.cuh`, `src/models/{qwen4,dory2,lfm3}/config.hpp`; Dory 2 verified `52.5 tok/s` `q4` / `31.5 tok/s` `q8`), full **Qwen4-35B-A3B** support for both `GSQ-RCO Q3_K` and **`UD3.5 UD-Q3_K_XL`** (`IQ3_S`/`IQ4_XS`/`IQ4_NL` + `Q4_K`-`Q8_1` GPU `sm_86` kernels with `0 LDC` shared/register LUTs and SWAR sign, plus AVX2 `dot_tile` / unpack-once `4×T` CPU kernels — `Opt 5–8`, `Iter 3`), **QSA + indexer** (`tail[pos & 15]` ring fix `17d3cc1`, `int8`/`q8_0`/`fp16` KV, `128k` verified), **whole-model verify CUDA Graph + doorbell** (`H57`), **Split-K QSA decode attention**, **fused 512t register-state GDN**, **fused shared expert (`7→2` launches)**, **vectorized `Q4_K` down (`Iter 2`, `−28%`)** and **unsplit `Q6_K` LM head (`Iter 4`, `−47%`)**, **multi-step MTP (`--spec 3/4`, `Q4_MTP_MAX_T=5`, `TUFF_ITER1_NOSYNC=1`) + suffix lookup (`H29`) + `DraftPolicy`**, **host affinity (`Opt 4`: PLE→CPU1, main→CPU0)**, **`2 ms` CPU spin + AVX2 `q8_K` quant (`Opt 8`)**, **profile-ranked `STRP` cache (`Opt 9`: inverse-rank fix, per-layer slot allocation, rank tie-break, `admit_async` after `miss_go`)**, **`--record-profile` + `<pack_dir>/expert-profile.bin` auto-select in CLI (`Iter 5`, real UD3.5 profile installed)**, **chat template parity (`BUG-Q4-01`)**, and the earlier Inkling-2/VMM/KVQ milestones (`H21`, `H23`, `H26`, `H58`, `H74`, `H76`, `H77` `SWZ_MOE`, `H78` partial, `H79`, `H82–H85`). Current UD3.5 numbers: **`73.79–75.75 agg DEC`** (mean `74.95–76.76`, `fibonacci 81.38`), **`121.82 tok/s`** on `4,554-tok` copy/lookup decode (`hit=90.3%`), **`288.63 tok/s`** (`15.78 s`) on `4,554-tok` prefill; `GSQ-RCO Q3_K`: **`76.01–78.51 agg DEC`**.

---

## Priority 1 — Fixes & quick wins (Effort S, Low risk)

Land before large refactors or A/B sweeps so measurements reflect a clean, bug-free baseline:

| # | Item | Source | Refs | Notes / Acceptance |
|---|---|---|---|---|
| 1.1 | **MTP K/V catch-up** (`0..+8%` decode [est]) | Claude #2 | `src/engine.cu:2262-2274,2342,2547-2592`; Strata `core/mtp.cpp:3105` | Extract K/V-only MTP block into `mtp_catchup(pos0, next_tokens, T)` behind an env flag; run after `commit_verify` for `T = acc + 1` (covers all-accepted `p+n-1` gap and lookup-skipped rounds) in both `spec_step` and `spec_step_sampled`. Verify bit-identical greedy output at `--admit 0`, no acceptance drop, and add a test that no MTP cell below draft pos is unwritten. |
| 1.2 | **`forward_verify` failure check + `--spec` clamp** (High bug) | Claude, dsh | `src/engine.cu:1215,2297,2331`; `src/server_main.cpp:843` | Check return value of `forward_verify` (doorbell timeout / `T > 12` / KV OOM); emit nothing, set error, handle `k == 0` in callers; clamp `--spec`. |
| 1.3 | **CLI `-c` context limit check** (High bug) | Claude | `src/main.cpp:122,135,185`; `src/server_main.cpp:366` | Mirror the server context bound in CLI decode loops so runs past `-c` stop cleanly instead of hitting uninitialized verify output. |
| 1.4 | **`server_main.cpp` profile auto-select + missing flags** (Medium bug) | Both | `src/server_main.cpp:783-790`; `src/main.cpp:85-90` | Share `main.cpp` `<pack_dir>/expert-profile.bin` selection (currently hardcoded to `Q3_K` even on UD3.5!), validate profile header matches pack, and expose `--record-profile`, `--no-pin-mtp`, `--prof`, `--warmup`. |
| 1.5 | **Startup verify-graph pre-capture / warm-up** (cold start) | Both | `src/engine.cu:1227-1240,2074-2083`; `src/server_main.cpp:882-886` | Add `precapture_verify()` (run allowed `T` widths twice at init, then `reset()`) so cold `prompt1` does not capture graphs inside the measured request. |
| 1.6 | **Unpinned MTP layer cache starvation under Opt 9** (`0..+4%` default config) | Both | `src/expert_cache.cpp:65,300-358,488-515`; `src/engine.hpp:24` | Opt 9 allocates only 40 layers, leaving layer 40 with **1 slot** (~7.9/8 misses per draft token when `pin_mtp=false`). Either record layer 40 in a 41-layer `STRP` profile or reserve a small hot MTP quota. |
| 1.7 | **Minor correctness/test fixes** | Both | `src/server_main.cpp`; `src/suffix_drafter.cpp:333`; `src/kernels_sm86_moe.cu:3683-3727`; `src/engine.cu:2345-2352`; `tests/test_cpu_miss_pf.cpp:23` | Propagate client-disconnect / recv timeout in server; record position cursor in `propose_after`; fail loudly on missing `Q5_K`/`Q6_K` in prefill down-proj switch; call `observe_mtp` even with `--no-lookup`; clamp random test activations to `[-127, 127]` in `test_cpu_miss_pf.cpp` (resolves the 3,072 test-artefact mismatches; optionally check 3,072 real UD3.5 `IQ3_S` rows in CI). |

---

## Priority 2 — Head-to-head A/B vs latest `Strata v0.2.48` on our prompt corpus

Previous Strata comparisons used the stale `0.1.99` (`v0.2.47`) binary and pre-Iter-2–5 TUFF runs. Run one clean diagnostic + benchmark session after Priority 1:

1. **Rebuild `Strata v0.2.48` (`0ad1f3d24`, engine `0.1.100`)** and re-run head-to-head on our prompt corpus (`tests/prompts_11_domain.txt`, `4,554-tok` prefill & copy/lookup, cold `prompt1`) for both **`UD3.5 UD-Q3_K_XL`** and **`GSQ-RCO Q3_K`**.
   - *Baseline correction to keep in mind:* TUFF holds **2,770 trunk slots** (3,026 minus 256 pinned MTP) vs Strata's **2,670** — nearly equal, not 2.55×.
2. **Gate `DFlash-2` in Strata first:** **DONE (`Strata v0.2.48`, RTX 3070 Laptop, UD3.5):**
   - `casimir_surrogate_solver` (prose): `MTP 68.00` vs `DFlash-2 68.77 tok/s` (`+1.1%`).
   - `python_fibonacci` (code): `MTP 82.09` vs **`DFlash-2 88.93 tok/s`** (`+8.3%`).
   - `rust_binary_search` (code): `MTP 71.89` vs **`DFlash-2 78.48 tok/s`** (`+9.2%`).
   - **3-domain mean: `73.99` → `78.73 tok/s` (`+6.4%`).** *Decision: lowered the old `10%` gate — `+6.4%` mean (`+8.3–9.2%` on code) is worth porting in Priority 4 right after Priority 3.*
3. **TUFF prefill phase timers + `--pf-chunk 512`:** split per-layer time into router wait / CPU miss / GPU hits / dense / attention so Priority 3 targets the real bottleneck.
4. **`--pin-mtp` A/B on current `main`** (with Opt 9 + Priority 1.6; the `-1.6 tok/s` note dates from before Opt 9).
5. **Check `smaps` for hugepages** — **CONFIRMED no-op on `ntfs3`:** `experts_cpu.q4p` has `VmFlags: hg`, `KernelPageSize: 4 kB`, `AnonHugePages: 0 kB`, `FilePmdMapped: 0 kB`. Queued anonymous `pread` + `MADV_HUGEPAGE` for Priority 4 (`0–10%` CPU-miss time).

---

## Priority 3 — Layer-major prefill + GPU miss streaming (Effort L, main 4.1× gap)

**Gap:** `4,554-tok` prefill `TUFF 288.63 tok/s (15.78 s)` vs `Strata 1,193.94 tok/s (3.81 s)`. Strata walks the prompt **layer-major** over a super-chunk (5 sub-chunks of ~1K inside 1 super-chunk), borrowing ExpertCache tail slots (~53 KiB/tok vs TUFF's ~414–430 KiB/tok `PfScratch`) and streaming each missed expert **once** over PCIe (`10.95 GB` → `1.63 s` wire time) into fused int8 tensor-core MoE kernels (`IQ3_S`/`IQ4_XS` + `Q4_K`, default ON without `STRATA_PF_FUSED_NT=256`).

**Staged plan (keep legacy prefill behind env fallback + greedy parity gates):**
- **Stage 0 (done in Priority 2):** per-layer prefill timers and `--pf-chunk 512`.
- **Stage 1 — Layer-major skeleton + streaming ring (`450–760 tok/s` [est]):**
  - **Status: done, `TUFF_LM_PREFILL=1` by default.** `4,554-tok`, `--pf-chunk 512`, both packs in page cache: UD3.5 `327 → 480 tok/s`, Q3_K `337 → 422 tok/s`. Uploads are fully hidden behind compute (`dma_wait` < 10 ms); the rest is kernel time (UD3.5: dense + attention `5.3 s`, MoE `3.4 s`, head + MTP `0.55 s`), i.e. Stage 2.
  - Compact per-super-chunk state (`~43–65 KiB/tok`; `S=4096` ≈ `172–270 MiB`), borrowed via `release_tail_bytes` / `reclaim_tail_bytes` (`src/expert_cache.cpp:631-720`). Note: reclaimed slots come back **empty** — reload from profile or decode starts cold.
  - Keep existing `256–512` sub-chunks for attention/GDN/QSA/router (`Pass A`), then group all `S×K` tokens by expert once per layer (`Pass B`).
  - Ring of ~64 device slots (~105 MiB) + pinned host staging filled on `copy_stream` (`moe_launch_prefill_hits` at `src/kernels_sm86_moe.cu:3603` already takes per-expert pointers). Move final head + MTP warm-up after the last layer.
- **Stage 3 — Early uploads (`TUFF_LM_EARLY_DMA=1`, default on):** missed experts are uploaded as each Pass A sub-chunk's router reveals them, into a 96-slot ring. `4,554-tok`, `--pf-chunk 512`: `dma_wait` `0.9 s → 0.05 s` on UD3.5.
- **Stage 4 — CPU share for short prompts (`TUFF_PF_CPU_SHARE=1`, default on):** in prompts of up to 2,048 tokens, missed experts that serve at most 12 tokens run on the CPU instead of being uploaded. UD3.5: `337 → 597 tok/s` at 600 tokens, `520 → 819` at 1,000, `950 → 1213` at 2,000.
- **Pinned expert pack (`TUFF_PINNED_ARENA=1`, default off):** keeps `experts_gpu.q4p` in page-locked RAM, so uploads skip the staging copy. Costs the size of the file in RAM (`15.7 GiB` on UD3.5) and a read of the file at every start.
- **Stage 2 — Kernels (`900–1,150 tok/s` [est]):**
  - **Status: done, default on** (`TUFF_PF_DENSE_FAST`, `TUFF_PF_MOE_BIGTILE`, `TUFF_PF_QSA_FAST`, `TUFF_PF_GDN_FAST`; `0` restores the old kernels). `4,554-tok`, `--pf-chunk 512`: UD3.5 `484 → 1,111 tok/s`, Q3_K `426 → 1,085 tok/s`. Upload wait is now visible (`dma_wait` `0.7–0.9 s`): see Stage 3. `Q2_0` expert layers still use the 8-token kernels.
  - **Second pass, default on** (`TUFF_PF_Q80_PIPE`, `TUFF_PF_GDN_CHUNK`): `cp.async` two-stage `Q8_0` GEMM (bit-identical, `1.2–2.1x` at `T=512`) and a 16-token FP32 GDN scan (`2.0x`). `4,554-tok`, `--pf-chunk 512`, same session, flags off → on: UD3.5 `1,091 → 1,181 tok/s`, Q3_K `1,044 → 1,136 tok/s`; Pass A `-18%` on both.
  - Larger expert tiles than `Q4_PF_MOE_TILE=8`, then fused `sm_86` int8 `mma.sync` MoE kernels (`IQ3_S`/`IQ4_XS` GU + SwiGLU + `Q4_K` down).
  - Dense prefill upgrades: BF16/F32 GEMM/TC path (93 MB F32 + 71 MB BF16) and batched path for `nextn_eh_proj` (`Q4_K` MTP warm-up currently falls back to 4-row `dense_gemv`).

---

## Priority 4 — Follow-up decode & long-context levers (after Priority 2 A/B)

| # | Lever | Source | Gain [est] | Effort / Risk | Notes |
|---|---|---|---|---|---|
| 4.1 | **Wide-T for `T ≥ 5` + F32 router** — **done, `TUFF_WIDE_T=1` by default** | dsh #4 | Measured: `4,554-tok` copy/lookup `+7.6%` UD3.5, `+10.4%` Q3_K; `--spec 4` suite `+5.3%`; `0%` at `--spec 3` | S / bit-exact | Verify window: `T=5` `41.4 → 36.0 ms`, `T=6` `42.2 → 35.3`, `T=8` `49.0 → 43.6`, `T=12` `70.9 → 65.6` (UD3.5). Parity: `tests/test_wide_t.cu`. |
| 4.2 | **`cpu_miss_pool` single queue** — **built, `TUFF_CPU_POOL_V2=0` by default** | dsh #3 | Measured: `0%` on the suite and copy/lookup | M / bit-exact | Only the chunk sizing helps (IQ3_S: 1 miss `73 → 47 us`, 3 misses `149 → 131 us`); any-order down and the lock-free wake measure `0`. The reported `+100 us` from 3 to 4 misses came from a benchmark whose main thread was not pinned to CPU 0. |
| 4.3 | **MTP async graph chain (mapped `h_out_` spin)** | dsh #5 | `+5–8%` decode while MTP active | M / Low | Remove per-step `cudaStreamSynchronize` (`src/engine.cu:2104,2235`) using per-step graphs + mapped pinned token/margin buffers (Strata `core/mtp.cpp:3069-3345`). |
| 4.4 | **Hugepage-backed anonymous CPU expert buffer** | Claude #6 | `0–10%` of CPU-miss time | S / Low (~16.6 GB RAM) | Only if Priority 2 `smaps` confirms `MADV_HUGEPAGE` no-ops on `ntfs3`. |
| 4.5 | **Strata `sm_86` graph branches (`SIDE_MIXER=2`) + HC/dense fusion** | dsh #6 (Claude lower: `0–3%`) | `+2–8%` short-ctx decode (more long-ctx) | M–L / Low–Med | Fork GDN `beta_alpha` beside `attn_qkv_gate` and QSA indexer beside Q/K/V; fuse HC up + gate-reduce, fold GDN output `q8_1` quant; evaluate `Q8_V70` / `sh9` act staging. |
| 4.6 | **`QSA_ROWS` register-resident block scorer** (`H89`) — **done, `TUFF_QSA_ROWS=1` by default** | dsh §2(c) | Kernel only, simulated `128K` context: `T=4` `194 → 60 us`, `T=512` `23.9 → 4.4 ms`; `~0%` at `4K`. Long-context end to end not measured | M / bit-exact | Also tiles prefill queries by 8. Parity: `tests/test_prefill_kernels.cu`. |
| 4.7 | **DFlash-2 block drafter** — **done, opt-in via `--draft-model`** | Both | `cpp20_ring_buffer +14.2%`, `fib +8.2%`, `4,554-tok --no-lookup +28.5%`; 11-dom `80.0` vs MTP `83.8` | L / Med–High | Merged behind `--draft-model` (`dsh APPROVE`); MTP remains default. Draft-only `2.05–2.38 ms`, zero spills. |

### Backlog from `Strata v0.2.49` (`f9e0deb6b`)
- `8bdf26f57` — `Q8_0→FP16` pair dequant kernel on `sm_70+` (`STRATA_DQ_FAST`).
- `ad19a3964` — `vhead_bitplane` wider stage-2 grid + `Q6_K` 4-bit draft head planes (`DFlash-2`).
- `64b74b56d` — Conversation cache side-request parking without evicting long chats (feed directly into Phase 1 Conversation Park).
- `babcfccb8` — Remeasure miss share and wake adaptive tier when experts leave VRAM later.

---

## Deferred, research, and explicit non-items

- **Deferred / planned models:**
  - `FROST3` / `FROST3.5` / `FROST4` (Tundra `v0.3.0`) — deferred by user.
  - `LFM3-1.7B` (dense, 24 blocks ShortConv + gated GQA) — planned thin adapter over `src/core/` (config exists in `src/models/lfm3/config.hpp`; no engine yet).
- **Research / TTFT backlog:**
  - `HARP-Cache v2` (`H81`): prefix KV + GDN/ShortConv checkpoints (TTFT feature, not `tok/s`).
  - `H90` adaptive `top-k` + norm calibration (`token_alpha`, lossy/opt-in).
  - `H91` `PHOTON v3` post-L2 prefill compression (`C=8`, `>8K` prompts, opt-in).
  - `H92` `HayateQuant` `NC`/`LS` scales on `k8v4` (`Qwen4`) + `HQ K4/V2` for dense `≤9B`.
  - `H75` `DSpark` slimming (Inkling-2 only).
- **Explicitly not doing / do not re-propose:**
  - `--pcie-miss 1/2/4` (hurt on PCIe Gen3 x8: `54–58` vs `65.7`).
  - `--mtp-margin 0` (bypassed DraftPolicy and hurt: `52.1` vs `62.8`).
  - `STRATA_GDN_TC` (needs 122 KB SMEM — `sm_80`/`sm_90` only, RTX 3070 caps at 99 KB).
  - More `IQ3_S`/`IQ4_XS` GPU/CPU micro-tuning as a standalone track (no algorithmic gap vs stock Strata; `IQ3_S` `3,072` mismatch note was a test artefact from `-128` activations, verified `0` mismatches on 3,072 real UD3.5 rows).
  - `STRATA_RTX30_Q4` / `SH9` / `STRATA_PF_FUSED_NT=256` assumed in baseline (all opt-in/off in Strata's default 8 GB config).
  - Prior refuted/rejected hypotheses kept in git history & [experiment log](experiment-log.md): `H6`, `H22`, `H25`, `H27`, `H28`, `H53`, `H56`, `H73`, `H77` (`Q8_TC`), `H80`.
