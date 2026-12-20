# Qwen4-35B-A3B

| | |
|---|---|
| GGUF | Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL` (two-part GGUF) |
| Architecture | `qwen4exp` (also `qwen4_moe`): 40 blocks of the Qwen3.6 hybrid trunk (Gated DeltaNet + full attention on every 4th layer), width 2048, HyperConnections (4 streams), per-layer embeddings (PLE, 16 heads), 256 routed experts top-8 plus a shared expert, NextN MTP head; vocabulary 248,320 |
| Engine | [`src/qwen4_engine.c`](../../src/qwen4_engine.c), [`src/qwen4_gpu.cu`](../../src/qwen4_gpu.cu), QSA indexer kernels in [`include/qwen4_qsa.cuh`](../../include/qwen4_qsa.cuh), CPU misses in [`src/qwen4_cpu_expert.c`](../../src/qwen4_cpu_expert.c) |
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

## P0 Engineering Pass: H57, H29, H53 (2026-12-21, `GSQ-RCO Q3_K + ngram-Q8_0`)

All three P0 items from [roadmap.md](../roadmap.md) were implemented behind independent env toggles and
tested on RTX 3070 Laptop (`sm_86`, `-c 2048 -n 64 --warmup 16 --kv-quant q8_0 --ple-io ram --spec-mtp`)
with an **84-run randomized 7-domain A/B** (`scripts/bench.py`, `tests/prompts_corpus.json`, 3 passes,
`scratch/qwen4_p0_ab/ab_p0_4arm.json`):

| Arm | Flag | Geomean decode | vs `off` (95% CI) | Hit % / Slots | Parity (`sha256`) | Default |
|---|---|---:|---:|---:|---|:---:|
| `off` | all 3 `=0` | `43.10 tok/s` | baseline | `54.03%` / `2122` | `2a2535d8` | — |
| **`h57`** | `TUFF_QWEN4_BIG_GRAPH=1` | **`44.12 tok/s`** | **`+2.36%` `[+1.41%, +3.32%]`** *(7/7 domains, **FASTER**)* | `54.03%` / `2122` | `2a2535d8` *(exact)* | **ON (`1`)** |
| `h29` | `TUFF_QWEN4_SUFFIX=1` (+ `h57`) | `42.66 tok/s` | `−1.01%` `[−5.48%, +3.67%]` *(NOISE)* | `54.31%` / `2122` | `2a2535d8` *(exact)* | opt-in (`0`) |
| `h53` | `TUFF_QWEN4_BATCH_MOE=1` (+ `h57`) | `43.40 tok/s` | `+0.69%` `[−5.75%, +7.56%]` *(NOISE; `−1.6%` vs `h57`)* | `54.23%` / `2122` | `f2b84fc0` *(Q8_1 near-tie)* | opt-in (`0`) |

- **H57 (`TUFF_QWEN4_BIG_GRAPH=1`, default ON):** single-token `graph_layer[il]` fuses `trunk + 3× D2H`
  (with `cudaEventRecord(ev_router)` kept outside capture so host `cudaEventSynchronize` remains valid);
  verify batches (`n_tok=2..4`) capture `graph_verify_a` (30 GDN layers Phase A + checkpoints),
  `graph_verify_b` (40 layers `hc_mix + router + topk + 3× D2H`), and `graph_verify_s` (batched shared
  expert overlapped with host sync and CPU misses). Cuts `batch2` verify from `38.28 → 36.90 ms` and
  single-token `trunk+router+shexp` from `12.13 → 11.57 ms` (`47.39 → 49.24 tok/s`, peak `50.40` on
  Fibonacci prompt).
- **H29 (`TUFF_QWEN4_SUFFIX=0` default, opt-in `=1`):** hierarchical prompt-seeded suffix/n-gram lookup
  (`N=8→3`, `TUFF_QWEN4_SUFFIX_MIN=3`, `TUFF_QWEN4_SUFFIX_OVERRIDE_MIN=5`, `TUFF_QWEN4_SUFFIX_MAX=3`).
  On a verbatim JSON-copy prompt (bit-identical `sha256` `6ebcdb5e...`), it lifts acceptance from
  `75.9% → 97.1%` and `1.73 → 3.23 tok/step` (`48/48` suffix hits!), **but** `tuff`'s current `batch4`
  verify scales superlinearly (`ev_router_wait = 78.4–84.6 ms`, `3.28×` vs `batch2`'s `23.9 ms`;
  `GROUPED_MOE=0` saves `7.2 ms`), yielding `38.68–41.27` vs `44.87 tok/s`. Kept clean and opt-in until
  multi-row verify scales sublinearly.
- **H53 (`TUFF_QWEN4_BATCH_MOE=0` default, opt-in `=1`):** 2D-grid MoE + single-pass `k_h53_quant_q8_s16`
  + vectorized `uint32_t` `__dp4a` for `Q3_K`/`Q2_K` (37/41 gate/up, 39/41 down). `gpu_hits` stayed
  `5.22` vs `5.09 ms/tok` (~53 GB/s): 110-byte unaligned GGUF `Q3_K` blocks cap throughput via byte-safe
  loads and per-block scale unpacking. Needs an offline aligned repack (Strata-style) to approach GDDR6
  bandwidth.

## Qwen4 Sparse Attention (QSA + indexer)

Qwen4's full-attention layers (layers 3, 7, ..., 39 and the MTP block 40) carry a QSA indexer:
`qwen4exp.attention.compress_ratios = 4`, `attention.indexer.head_count = 4`,
`key_length = 128`, `top_k = 2048`, plus BF16 `indexer.q_proj` `[2048, 512]`, `indexer.k_proj`
`[2048, 128]` and F32 `q_norm`/`k_norm` `[128]` tensors. QSA is implemented in
`include/qwen4_qsa.cuh` (kernels) and `src/qwen4_gpu.cu` (model integration), with metadata/tensor
binding in `src/qwen4_engine.c` / `include/qwen4.h`.

**Toggle:** `TUFF_QWEN4_QSA` is on by default when the GGUF has the indexer tensors and Qwen4
geometry (4 heads, 128 dims, block 4, top-k 2048); `TUFF_QWEN4_QSA=0` forces the legacy dense GQA
path for A/B comparison and skips indexer weights/cache allocation.

**Math (matches `q4_attn_ref.py` / Strata QSA):**

- Indexer query: BF16 `q_proj` on the attention input -> 4 heads x 128 dims; RMSNorm with the
  stored GGUF `q_norm` gamma (GGUF already stores `1 + w`); partial NeoX RoPE on the first 64 dims
  at the token position.
- Indexer keys: raw 128-dim BF16 `k_proj` per token; each completed block of 4 tokens is pooled
  by its 4-cell mean, RMSNorm with the stored `k_norm` gamma, and rotated on the first 64 dims at
  the block's **first** position (`4*b`).
- Score for completed block `b`: `sum_h relu(q_h . k_b)` over the 4 indexer heads (the common
  `1/sqrt(128)` positive factor is omitted as in Strata's score/select kernels and does not
  change top-k order).
- Selection: the 512 highest-scoring completed blocks (ties -> lowest block index), emitted in
  ascending cell order, plus the unfinished tail cells. Selection width follows the HF reference
  `min(n_kv, 2048 + n_kv % 4)`; when `n_kv <= 2051` all cells are selected and the attention
  kernel uses the identity list. Scoring/top-k are skipped in that regime.
- Attention: GQA (16 query heads, 2 KV heads) softmax over the selected cells, multiplied by
  `sigmoid` of the gate half of `attn_q`. Both `q8_0` and `fp16` KV caches are supported; the MTP
  draft layer uses its own fp16 cache and its own indexer state.
- Chunked prefill (1024-token chunks, 256-token sub-slices) and MTP speculation share the same
  kernels. Decode is CUDA-graph capturable: all position-dependent values are read from the
  existing device `d_pos` scalar inside the kernels. Rejected speculative tokens overwrite the
  same tail slot / pooled block on the next accepted token, so the indexer state needs no extra
  rollback copy.

**Kernel layout:**

- `k_qsa_ix_q_norm_rope`, `k_qsa_indexer_append`: query norm+RoPE and raw-key append/4-cell
  pooling (batched append walks tokens in position order).
- `k_qsa_block_scores`, `k_qsa_block_topk`: 8-warp FP32 block scorer and 4-pass radix block
  selection (ties lowest index, ascending cells, tail appended). Ported/adapted from Strata's
  `qsa_select.cu` / `qsa.cu` (see `ATTRIBUTION.md`).
- `k_qsa_attn_row_shared` (prefill/verify): one block per `(query, kv_head)` with 8 warps (one per
  query head), K/V dequantized once into shared memory per selected cell and tiled 8 cells at a
  time; `k_qsa_attn_split_shared` (decode/MTP): `(kv_head, 16 splits)` blocks of 8 warps with the
  same shared-KV tiling, reusing the existing `k_attn_sdpa_combine` merge + sigmoid gate.
  `k_qsa_attn_row` / `k_qsa_attn_split` are fallbacks for other head geometries.

**VRAM at 128k context (RTX 3070 8 GB, Q3_K, `--kv q8_0 --ple-io ram --spec-mtp`):**

| | dense (`TUFF_QWEN4_QSA=0`) | QSA (`TUFF_QWEN4_QSA=1`) | delta |
|---|---:|---:|---:|
| indexer layers | 0 | 11 (10 trunk + MTP) | +11 |
| indexer pooled-key cache (f32) | 0 | 176.0 MiB (16.0 MiB/layer) | +176.0 MiB |
| indexer raw tail | 0 | ~16.5 KiB | +0.02 MiB |
| shared QSA scratch (proj/score/ids) | 0 | 4.6 MiB | +4.6 MiB |
| BF16 indexer projection weights | 0 | ~27.5 MiB | +27.5 MiB |
| LFRU expert cache | 1324 slots / 2565.2 MiB | 1206 slots / 2336.6 MiB | **-118 slots / -228.6 MiB** |
| VRAM used after init | 7462.5 MiB | 7460.5 MiB | -2.0 MiB |

The measured slot delta includes CUDA allocation rounding (the requested QSA state/weights/scratch
are ~208 MiB). At the harness's `-c 2048` with MTP, slots are 2135 (dense) vs 2122 (QSA), and the
expert-cache hit rate is 55.0% vs 54.0%.

**Tests:**

- New `tests/test_qwen4_qsa.cu` / `qwen4-qsa-test`: CPU reference vs GPU kernels for append/pool
  (single batch and split appends), block scoring, top-k selection at the identity boundary and
  long context, exact tie rules (all-equal, split levels, negatives, NaN/-0.0), and identity
  no-op — PASS in both `build/` and `build-srv/`.
- `qwen4-quant-test`, `tuff --selftest-quant`, `q35-side-test` — PASS in both build trees.
- Short-context parity (`-c 4096`, `-c 8192` fp16 KV, `-c 131072` with `--spec-mtp`):
  `TUFF_QWEN4_QSA=1` produces **bit-identical greedy tokens** to `TUFF_QWEN4_QSA=0` (32/32 tokens,
  both q8_0 and fp16 KV; MTP output identical too).

**Randomized interleaved A/B (`scripts/bench.py`, all 7 corpus domains, 3 passes, `-c 2048 -n 64
--warmup 16`, `--kv-quant q8_0 --ple-io ram --spec-mtp`; arms `dense:TUFF_QWEN4_QSA=0` vs
`qsa:TUFF_QWEN4_QSA=1`):**

| Domain | dense tok/s | qsa tok/s | ratio |
|---|---:|---:|---:|
| STEM (ML + Physics + Code) | 40.95 | 48.36 | +18.09% |
| Software Engineering & Web | 41.38 | 41.58 | +0.48% |
| Theoretical Physics | 44.61 | 46.36 | +3.92% |
| History & Humanities | 41.29 | 39.75 | -3.71% |
| Literature & Philosophy | 42.36 | 41.68 | -1.61% |
| Medicine / Biology / Chemistry | 43.92 | 43.09 | -1.90% |
| Law & Economics | 40.89 | 42.26 | +3.37% |
| **geomean** | **42.18** | **43.21** | **+2.45%** |

- Decode: geomean 1.0245 (+2.45%), 95% t-CI [-3.85%, +9.15%], n=7 — verdict **NOISE**.
- Prefill: geomean 51.52 vs 51.39 tok/s; ratio 0.9975 (-0.25%), 95% CI [-1.13%, +0.63%] — verdict
  **NOISE**.
- MTP speculation was enabled for both arms; expert-cache hit 55.0% (dense) vs 54.03% (QSA), slots
  2135 vs 2122. The corpus prompts are ~30-40 tokens, so `n_kv <= 2051` and QSA selects every cell
  (identity), as expected: the randomized A/B is an overhead/parity check, not the sparse regime.
  (`bench.py`'s Qwen4 spec line does not match its acceptance regex, so accept_pct is not in the
  JSON; the CLI/server logs report 92.8-98.8% acceptance for both arms.)

**Long-context scaling (128k ctx, `-c 131072`, q8_0 KV, `--ple-io ram --spec-mtp`, same
`bench_http.py` prompts, 160 generated tokens):**

| Test (ctx) | tuff dense pp / tg | tuff QSA pp / tg | Strata QSA pp / tg | QSA vs dense |
|---|---:|---:|---:|---:|
| short (~63 tok) | 60.1 / 44.6 | 60.5 / 44.4 | 153.5 / 96.8* | ~1.0x |
| long_2048 | 368.9 / 37.8 | 450.2 / 39.6 | 1262.6 / 112.3 | 1.22x / 1.05x |
| long_16384 | 137.5 / 11.6 | 515.2 / 39.1 | 1719.0 / 121.3 | 3.75x / 3.37x |
| long_32768 | 76.1 / 6.48 | 495.7 / 39.0 | 1756.5 / 119.0 | 6.51x / 6.02x |
| long_65536 | — | 481.9 / 37.7 | — | — |
| long_131072 (128,564 tok) | — | 442.3 / 37.4 | — | — |

Short and 2k dense were re-verified on the current binary (60.1/44.6, 368.9/37.8); 16k/32k dense
and Strata values are the saved pre-QSA baseline from
`scratch/q3k_128k_compare/head_to_head_summary.json` (`*` short Strata is `short_unique`, tuff QSA
short is `bench_http` `short`, both ~62-63 tokens). At 16k/32k QSA is ~3.0-3.5x slower than
Strata, mainly because tuff keeps the FP32 SIMT QSA attention/indexer path and the PF6 MoE
prefill/streaming engine rather than Strata's tensor-core prefill kernels. Both 64k and 128k
complete with finite outputs, no OOM, and VRAM ~7655 MiB peak.

**32k needle-in-a-haystack (`scratch/qsa_ab/needle_32k_qsa.json`):** prompt of 31,956 tokens built
from all 7 `tests/prompts_corpus.json` domains (479 documents), with two unique synthetic codes
inserted near the beginning (~5%) and middle (~50%): `QSA-NEEDLE-7F3A-9C2D` and
`QSA-NEEDLE-C8E1-4B6A`. QSA with q8_0 KV + MTP answered exactly
`"QSA-NEEDLE-7F3A-9C2D, QSA-NEEDLE-C8E1-4B6A"` (31,979 prompt tokens at 401.8 tok/s prefill, 32
generated tokens at 30.6 tok/s, 13/19 draft accepted, wall 80.7 s) — no dropped needle.

**Caveats / remaining gaps:** state is stored f32 (Strata's int8/bf16 cache compression is not
implemented); the indexer score is SIMT FP32 rather than tensor-core TF32/INT8; Strata's ward/LSA
cluster selection, paged KV/elastic pools and KV streaming are not ported; `--kv-quant f32` maps
to tuff's fp16 Qwen4 KV cache (there is no separate f32 cache mode). Artifacts (A/B JSON/log,
long-context JSON/logs, needle JSON, test logs) are under
`/home/nii/.gemini/antigravity/brain/fe9bab26-dd88-4096-8f83-b8fe77cb744d/scratch/qsa_ab/` and
`runs/bench_qsa_ab_20261220_201505.json`.

## Known Bugs

### BUG-Q4-01: `tuff-server` rendered the Qwen3.5 chat template instead of the Qwen4 template — **fixed**

- **Recorded:** 2026-12-20
- **Fixed:** 2026-12-20
- **Severity:** High for `Qwen4-35B-A3B` instruction/JSON fidelity & judge calibration.
- **Root cause:** `src/qwen35/q35_template.c` (`q35_render_chat`) implemented only the Qwen3.5
  template. The exact `tokenizer.chat_template` embedded in
  `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` differs in more places than the original
  report noted:
  1. **Always emits a reasoning-effort system preamble:**
     `<|im_start|>system\nReasoning effort is set to <effort>.<|im_end|>\n` (with optional
     tools appended to that same system turn). `effort` resolves from `enable_thinking`
     (`none`/unset → `high`, `false` → `off`, conflicts raise) and `reasoning_effort`
     (`xhigh | high | low | off`); `preserve_thinking` defaults to true and, when false,
     drops assistant reasoning before the last user turn.
  2. **Generation prompt:** thinking off is `<|im_start|>assistant\n<think></think>`
     (not `<think>\n\n</think>\n\n`); thinking on is `<|im_start|>assistant\n<think>` with
     no newline.
  3. **Assistant history is compact on every turn:**
     `<|im_start|>assistant\n<think>{reasoning}</think>{content}` (+ tool calls), with
     reasoning and content trimmed; inline `<think>` in content is not parsed.
  4. **Tools block differs:** `# Tools\n\nYou may call one or more functions...`,
     `<tools>\n` + one JSON tool per line, and a shorter `<tool_call>` format example;
     tool specs are normalized to `{"type":"function","function":...}`.
  5. **Tool turns differ:** each tool result is `<|im_start|>tool\n{content}\n<|im_end|>\n`;
     runs of tool results are stably reordered by matching explicit `tool_call_id` against
     the preceding assistant `tool_calls` ids (unresolved ids or non-text content keep
     input order).
  6. **Roles/content:** `developer` maps to `system`; system messages are emitted wherever
     they appear; system/user/tool content is not trimmed; image/video/audio content parts
     emit the template's placeholder tokens. (`q35_template.c` already mapped `developer`
     to `system`; the original note that it rejected the role was inaccurate.)
- **Fix:** added a Qwen4 renderer variant (`q35_render_chat_ex` with
  `Q35_TEMPLATE_QWEN4`) in `src/qwen35/q35_template.c`; `q35_server.c` selects it for
  `TUFF_ARCH_QWEN4_MOE` / `TUFF_ARCH_QWEN4EXP_MOE`, resolves
  `chat_template_kwargs.{enable_thinking,reasoning_effort,preserve_thinking}` plus the
  top-level OpenAI `reasoning_effort` field (`low|high|xhigh`, and
  `none|off` → thinking off), and exposes the template name as `qwen4` in `/props`.
  Qwen3.5/Qwen3.6 keep the original path byte-for-byte.
- **Verification:**
  - `build/q35-side-test` and `build-srv/q35-side-test`: all pass, including new Qwen4
    cases and the existing Qwen3.5 regression cases.
  - Qwen3.5 G8 fixture replay: `G8: PASS (47 cases, 0 failures)` (both build dirs).
  - New Qwen4 CLI fixture replay (`tests/qwen35/fixtures/qwen4_template.json`):
    `G8: PASS (16 cases, 0 failures)`.
  - 30-call judge prompt parity vs `llama-server --jinja /apply-template`:
    **30/30 prompts byte-identical, token ids identical, total 44,728 tokens**
    (before: `44,398`, exact `−11` tokens/prompt; llama.cpp: `44,728`).
- **Historical impact before the fix (10-question `heldout_v2` judge A/B, 30 calls,
  `enable_thinking=false`, `c=8192`, `temperature=0.0`):**
  - **Prompt tokens:** `tuff-server` = `44,398` vs `llama-server --jinja` = `44,728`.
  - **Output tokens:** `tuff-server` = `14,418` vs `llama-server` = `12,531` (+15% verbosity).
  - **Speed (30 calls, JSON 30/30 both):** `tuff-server` = **`582.4 s`**
    (`pp=215.2 tok/s`, `tg=39.4 tok/s`) vs `llama-server -ngl 99 -cmoe -fa on` =
    `689.8 s` (`pp=160.7 tok/s`, `tg=30.5 tok/s`) — `tuff` **1.18× faster wall time**.
  - **Agreement vs `gemini-4-hydrogen` (`graded_rel`, `n=10`, 50 paper grades):** `tuff`
    `mean_top5=2.08` (`bias=+0.26`, exact `36/50`) vs `llama.cpp` `1.80` (`bias=−0.02`,
    exact `37/50`; Hydrogen `1.82`).
- **Still to measure:** the 30-call judge A/B on `tuff-server` was not re-run in this
  session (no CUDA device exposed in the session sandbox), so speed/agreement after the
  template fix remains to be recorded. Prompt rendering/tokenization parity is verified
  exactly.
- **Caveats:** media ingestion is not implemented by the server (the template placeholder
  tokens are rendered for image/video/audio content parts); `continue_final_message` /
  trailing-assistant prefill is not implemented by `tuff-server`; the non-standard
  `reasoning` message field follows the embedded template, while current llama.cpp drops
  it before Jinja.
- **Repro artifacts:** `/home/nii/.gemini/antigravity/brain/fe9bab26-dd88-4096-8f83-b8fe77cb744d/scratch/{bench_qwen4_judge.py,qwen4_tuff.json,qwen4_llama.json}`.
