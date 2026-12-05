# Inkling 2 Mini on tuf — what it takes

What `tuf` is missing to run **Thinking Machines Lab Inkling 2 Mini** (`general.architecture = inkling2_loop`),
and where to borrow each missing piece from. Nothing here is implemented yet.

Target hardware is unchanged: RTX 3070 Laptop 8 GB (sm_86, ~7,880 MB usable), Ryzen 9 5900HX (AVX2),
64 GB DDR4-3200. Correctness reference stays llama.cpp (token-identical greedy).

Sources: [unsloth run guide](https://unsloth.ai/docs/models/inkling-2-mini),
[`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (model card +
`Mainline_Support/README.md` + `dspark/README.md`), [thinkingmachines announcement](https://thinkingmachines.ai/news/inkling-2-mini/),
and the GGUF header of `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file` read directly.
Apache 2.0, 26.4B total / 3.4B active (5.4B weight activations per token with the loop), vision-capable.

## 1. Why this model is worth engine work here

The loop is the point. 24 stored layers in four blocks of six; blocks 1–2 (layers 6–17) run **three times**,
so a token does **48 layer applications over the weights of 24**. Two consequences for a machine whose
bottleneck is host→device expert traffic:

- **Weight reuse within a single token.** 36 of 48 applications hit the 12 core layers. tuf's whole premise
  (per-expert VRAM caching, CPU/GPU split by locality) pays off in proportion to reuse, and no model we run
  has reuse structurally built in like this. Whether it *realises* as cache hits depends on routing stability
  across passes — see H70, which must be measured in llama.cpp **before** any kernel is written.
- **Cheap KV.** 20 of 24 layers are sliding-window (1024); only layers 5, 11, 17, 23 are global. Counting
  loop passes that is **8 global applications** and 40 window-capped ones, so KV grows at ~17 KB/token at
  q8_0 (derived, §6) against 45 KB/token for Qwen3.6-35B-A3B today.

The honest counter: there is **no published quality comparison against Qwen3.6-35B-A3B**, our current
daily driver. The vendor compares against Qwen3.8-27B and Gemma 4 31B, and against Qwen3.6-35B-A3B only on
Stanford's intelligence-per-watt (0.703 vs 0.430), which is not a capability number. Vendor-stated weak
spots are multi-turn chat (MultiChallenge 50.0%) and many-constraint instructions (ComplexConstraints 33.4%).
Measure it in `../sandbox` on our own tasks under llama.cpp before committing to the engine.

## 2. Model file

Take **`Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file`** (17.6 GB), rename to `.gguf`.

Two layouts exist in that repo and they are not interchangeable: the root files are Unsloth's looped layout
(Unsloth Studio / their prebuilts only); `Mainline_Support/` holds the same tensors byte for byte in the
`inkling2_loop` layout mainline reads. Only metadata and tensor names differ. **We use `Mainline_Support/`** —
it is the layout mainline documents, so it is the layout our oracle speaks.

Why Q4_K_XL and not the smaller files: all three 4-bit quants keep the *same* 40 NVFP4 expert tensors
(layers 0–19, straight from the checkpoint, no requantisation). They differ only in layers 20–23 (MXFP8 in
the source) and the head:

| file | GB | KLD vs Q8_K_XL | top-1 | dtypes outside NVFP4 / BF16 / F32 | new dequant paths for tuf |
|---|---:|---:|---:|---|---|
| UD-IQ4_XS | 15.73 | 0.0109 | 97.7% | Q8_0 ×126, Q6_K ×19, Q5_0 ×3, Q5_K ×3, Q4_K ×1, IQ4_NL ×1, IQ4_XS ×1 | NVFP4 + 4 more |
| UD-Q4_K_M | 16.61 | 0.0108 | 97.9% | Q8_0 ×150, Q5_K ×4 | NVFP4 + Q5_K |
| **UD-Q4_K_XL** | **17.63** | **0.0107** | **98.0%** | **Q8_0 ×154** | **NVFP4 only** |
| UD-Q8_K_XL | 22.87 | reference | — | Q8_0 / BF16 | NVFP4 only |

1 GB and 0.0001 KLD is not worth a Q5_K kernel. Note the file name is a label, not content: Q4_K_XL contains
**no Q4_K tensor at all** (`general.file_type = 7` = `MOSTLY_Q8_0`); its four bits are the original NVFP4.

Optional add-ons, both skippable for phase 1: `mmproj-F16.gguf` (639 MB, vision) and
`Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file` (0.50 GB, DSpark block drafter, mainline format).

## 3. GGUF metadata (verbatim, from the header)

```
inkling2_loop.block_count 24          inkling2_loop.embedding_length 2304
inkling2_loop.context_length 1048576  inkling2_loop.rope.dimension_count 0      # no RoPE at all
inkling2_loop.loop.start 6            inkling2_loop.loop.end 18
inkling2_loop.loop.count 3            inkling2_loop.loop.gate_rank 64
inkling2_loop.loop.varying false
inkling2_loop.attention.head_count [24 ×24]   head_count_kv [8 ×24]  key/value_length 128
inkling2_loop.attention.sliding_window 1024
inkling2_loop.attention.sliding_window_pattern [T T T T T F  T T T T T F  T T T T T F  T T T T T F]
inkling2_loop.attention.relative_length 16    relative_extent 1024   relative_clip 8.0
inkling2_loop.attention.qk_clip 22.627417     log_scale_floor 8192   log_scale_alpha 0.1
inkling2_loop.attn_res.block_size 6           inkling2_loop.shortconv.l_cache 4
inkling2_loop.expert_count 128                expert_used_count 8
inkling2_loop.expert_feed_forward_length 1152 expert_weights_scale 8.0
inkling2_loop.activation.situ_beta 4.0        situ_linear_beta 25.0
inkling2_loop.final_logit_softcapping 30.0    layer_norm_rms_epsilon 1e-06
inkling2_loop.vocab_size 201024               vocab_size_unpadded 200058
general.sampling.temp 1.0  top_p 1.0  top_k 0  min_p 0.0
```

`sliding_window_pattern` is `true` = windowed; the four `false` entries are the global layers 5/11/17/23.
The sampler should read `general.sampling.*` from the file — those are the vendor's recommended values
(temp 1.0, no truncation), not our usual greedy default.

## 4. Tensor inventory (744 tensors, from the same header)

Global (5): `token_embd` Q8_0 `[2304, 201024]`, `output` Q8_0 `[2304, 201024]`, `token_embd_norm`,
`output_norm`, `output_res_query` (F32 `[2304]`).

Per block, all 24 layers:

| tensor | shape | type | note |
|---|---|---|---|
| `attn_q` / `attn_gate` | `[2304, 3072]` | Q8_0 | 24 heads × 128; `attn_gate` is output gating, not a router |
| `attn_k` / `attn_v` | `[2304, 1024]` | Q8_0 | 8 KV heads × 128 |
| `attn_output` | `[3072, 2304]` | Q8_0 | |
| `attn_rel` | `[2304, 384]` | Q8_0 | relative path, 24 heads × `relative_length` 16 |
| `attn_rel_bias` | `[16, 1024]` | F32 | over `relative_extent` 1024 |
| `attn_q_clip` / `attn_rel_clip` | `[128, 24]` / `[16, 24]` | F32 | per-head clip scales (`qk_clip`, `relative_clip`) |
| `attn_sink_proj` | `[2304, 24]` | BF16 | per-head attention sink, computed from the residual |
| `attn_k_conv` / `attn_v_conv` | `[4, 1024]` | F32 | depthwise shortconv on K and V, `l_cache` 4 |
| `attn_post_conv` / `ffn_post_conv` | `[4, 2304]` | F32 | depthwise shortconv on the block outputs |
| `attn_norm` | `[2304]` | F32 | **windowed layers only** (0–4, 6–10, 12–16, 18–22) |
| `attn_{q,k,v}_inp_norm` | `[2304]` | F32 | **global layers only** (5, 11, 17, 23) — three separate input norms |
| `attn_{k,v}_conv_proj` | `[2304, 32]` | BF16 | **global layers only** — input-dependent conv taps (4 taps × 8 KV heads) |
| `attn_res_query` | `[2304]`, or `[2304, 3]` on global layers | F32 | attention-residual read (`attn_res.block_size` 6) |
| `ffn_res_query` | `[2304]` | F32 | same, FFN side; `output_res_query` closes it at the head |
| `ffn_gate_inp` | `[2304, 128]` | F32 | router; `exp_probs_b.bias` `[128]` F32 is its bias |
| `ffn_gate_up_exps` | `[2304, 2304, 128]` | NVFP4 (L0–19) / Q8_0 (L20–23) | gate and up fused, 2 × 1152 |
| `ffn_down_exps` | `[1152, 2304, 128]` | NVFP4 (L0–19) / Q8_0 (L20–23) | |
| `ffn_{gate_up,down}_exps.scale` | `[128]` | F32 | **per-expert scale, L0–19 only** — see §5.1 |
| `ffn_norm` | `[2304]` | F32 | |

Core layers 6–17 only, the loop controller (13 extra tensors per layer, all F32):
`loop_{q,k,v,ffn}_ctrl_down [4608, 64]`, `loop_{q,k,v,ffn}_ctrl_forget [64, 2304]`,
`loop_{q,k,v,ffn}_ctrl_gain [64, 2304]`, `loop_msg_query [2304, 4]`.

Shapes say this is a **rank-64 gated state carried between passes** (forget/gain), not a plain re-execution
of the block — so the three passes are sequentially dependent and `loop_msg_query`'s 4 slots look like
per-pass reads. The exact recurrence must be read off the reference (§5.2), not guessed from shapes.

## 5. What tuf does not have

### 5.1 NVFP4 — the gate

All 11.5 GB of four-bit weight in the file is `GGML_TYPE_NVFP4` (ggml type **40**: 64 values in 36 bytes,
32 bytes of packed nibbles + 4 × E4M3 block scales). tuf has Q4_K / Q6_K / Q8_0 / Q8_1 and nothing else, so
**no quant in this repo is loadable today** — the choice of file in §2 only minimises what has to be written.

Needed:
- CUDA dequant + MMVQ-style dot for NVFP4 (sm_86 has no hardware FP4; this is a software unpack).
- An AVX2 host path, because the experts are exactly what lives on the host on this machine.
- The `*_exps.scale [128]` tensors must be applied **per expert on every pass**. This is the one bug
  mainline shipped and fixed: builds before b12611 lost the per-expert NVFP4 scales on passes 2 and 3 and
  produced perplexity ≈130 instead of 7.65. Our oracle must cover pass 2 and 3 output, not just pass 1.

Before writing any of it, confirm NVFP4 unpack throughput on sm_86 and on Zen 3 is in the same class as our
Q4_K path (H71). If it is not, the rest of this document is academic.

### 5.2 Architecture

New engine, not a port of `qwen35moe`. `src/inkling2_*.{c,cu}` + `include/inkling2_*`, bound through
`model_detect_arch()` → `inkling2_engine_vtable`, per the separation principle in `LFM25_ROADMAP.md` §1.
New mechanisms, roughly in descending order of risk:

1. **Loop core**: 3 passes over layers 6–17 with per-pass KV *and* per-pass shortconv state, plus the
   rank-64 gated controller above. Cache slots for the looped layers are expanded ×3 at load.
2. **Attention**: no RoPE. Position comes from the relative path (`attn_rel` + `attn_rel_bias`, extent 1024),
   log-scaling above 8192 (`log_scale_floor`, `alpha` 0.1), L2 clipping on Q and on the relative term,
   value norm without gamma, a data-dependent per-head sink, output gating, and two different norm layouts
   (one `attn_norm` on windowed layers, three `*_inp_norm` on global ones).
3. **Hybrid window**: 1024-wide SWA on 40 of 48 applications, full attention on 8. This is a VRAM win but
   needs a ring KV for the windowed layers, which neither existing engine has.
4. **Shortconv** on K, V and both block outputs. `lfm25_engine.c` already does depthwise conv with an
   `l_cache` state — closest existing code in the repo. Global layers additionally *generate* their K/V taps
   from the residual (`attn_{k,v}_conv_proj`).
5. **Attention residuals** across blocks of 6: `*_res_query` reads, `[2304, 3]` on global layers.
6. **MoE**: fused `ffn_gate_up_exps`, router bias `exp_probs_b`, `expert_weights_scale` 8.0, softcaps on the
   gate (4.0) and up (25.0) branches, and `final_logit_softcapping` 30.0 at the head.

### 5.3 Tokenizer and chat template

Vocab 201024 padded / 200058 real, tiktoken-style, and `ignore_merges` must be on (mainline commit
`d2bceda`, "vocab: enable ignore_merges for inkling2"). The chat template is **not ChatML**: role tokens
`<|message_user|>` / `<|message_model|>` / `<|message_system|>` / `<|message_tool|>`, `<|content_text|>` /
`<|content_xml|>` content markers, `<|end_message|>`, a `tool_declare` system message carrying the tool JSON,
and a mandatory "Thinking effort level: *x*" system message where *x* comes from
`reasoning_effort` ∈ {none 0.0, minimal 0.1, low 0.2, medium 0.7, high 0.9, xhigh/max 0.99} or a float in
[0.0, 0.99], default 0.9. The template is embedded in the GGUF; mainline's parser landed in `dd53f70`
("chat: improve inkling parser/grammar"). Server work equivalent to backend B's Qwen3.5 template plus
tool-call and reasoning parsing.

### 5.4 Vision — out of scope

`mmproj` is a separate 23-layer ViT. Skip it; text-only is a complete deliverable and alasin does not need
image input today.

## 6. Memory budget on the target machine (derived, not measured)

Weights, UD-Q4_K_XL: experts L0–19 NVFP4 **11.5 GB** (1.019B params/layer at 0.5625 B/param),
experts L20–23 Q8_0 **4.3 GB**, `token_embd` + `output` Q8_0 **0.98 GB**, attention Q8_0 **0.68 GB**,
F32 norms/controllers/scales the rest — 17.6 GB total.

Dense (everything but the experts) is only **~1.7 GB**, which is the second structural gift: it sits in VRAM
permanently and leaves the whole remaining budget to the expert cache.

KV, counting loop passes: 8 global applications × 2 × 8 heads × 128 = 16,384 values/token
→ **32 KB/token at f16, ~17 KB/token at q8_0**; the 40 windowed applications are capped by the 1024 window at
**168 MB f16 / ~89 MB q8_0** regardless of context. So 128k context costs ~2.3 GB at q8_0 against ~5.4 GB
for Qwen3.6-35B-A3B. Shortconv state across all 48 applications is ~5 MB. Note KV quantisation is still
unimplemented in tuf (PLAN.md lever 1) — F32 KV would make 128k cost ~8.6 GB and is a non-starter here.

Expert cache: one expert-layer slot is `(2304 × 2304 + 1152 × 2304)` params = 7.96M → **4.48 MB at NVFP4**,
2.3× our current 1.945 MiB slot. With 7.88 GB usable − 1.7 dense − 2.3 KV@128k − ~0.5 CUDA ctx/scratch there
is ~3.4 GB for the pool ≈ **760 slots against 3,072 expert-layer entities (25% capacity)**, where Qwen today
runs 2,500 slots against 5,120 (49%) for a 71.9% hit rate. Per token there are 8 × 48 = **384 expert-layer
fetches**, of which 288 fall on the 12 core layers. At 25% capacity the pool only pays if those 288 fetches
collapse onto far fewer distinct experts — which is H70, and which decides the whole project.

## 7. Borrow map

Mainline llama.cpp is the reference implementation and our oracle. `inkling2_loop` landed in
[#32694](https://github.com/ggml-org/llama.cpp/pull/32694), the per-expert NVFP4 scale fix in
[#32704](https://github.com/ggml-org/llama.cpp/pull/32704); **any build from b12611 works**, earlier ones are
silently wrong. Our checkout `~/src/llama.cpp` was at `82503b4` (2026-11-13), before both — pull first.

| need | where |
|---|---|
| NVFP4 CUDA dequant / dot | `ggml/src/ggml-cuda/convert.cu`, `template-instances/mmq-instance-nvfp4.cu`, `mmvq.cu`, `mmq-vec-dot.cuh` |
| NVFP4 host dequant (AVX2) | `ggml/src/ggml-cpu/arch/x86/quants.c`, `ggml/src/ggml-cpu/quants.c` |
| block layout constants | `ggml/include/ggml.h:259`, `gguf-py/gguf/constants.py` (`NVFP4 = 40`, `(64, 4 + 32)`) |
| arch graph, loop, hybrid window, sinks | `src/llama-model.cpp` (`LLM_ARCH_INKLING2_LOOP`), `llama-graph.{h,cpp}`, `llama-hparams.{h,cpp}`, `llama-arch.cpp` |
| per-pass cache expansion | `src/llama-arch.cpp` (`LLM_ARCH_INKLING2_LOOP: // the loop tensors are not saved and the cache slots are expanded at load`), `llama-context.cpp` |
| tensor names | `gguf-py/gguf/tensor_mapping.py` |
| tokenizer flag | commit `d2bceda` (`ignore_merges` for inkling2) |
| chat template / tool-call parser | commit `dd53f70`, `common/chat*.cpp` |
| DSpark drafter (later) | [#32218](https://github.com/ggml-org/llama.cpp/pull/32218) at `e4b1cb531`; needs the `Mainline_Support/` drafter file, 1.1–1.2× measured by unsloth with `--spec-draft-n-max 5` |

The unsloth fork ([`b12631-mix-acc0843`](https://github.com/unslothai/llama.cpp/releases/tag/b12631-mix-acc0843))
is the path for the **root** GGUFs and has DSpark pinned, so it is the quickest way to get a working
reference *today* — but it reads the other layout, so do not mix its model files with mainline's. Use
mainline for the oracle; use the fork only to cross-check behaviour.

Reference run (mainline, the file from §2):

```bash
./build/bin/llama-server \
    -m Inkling-2-Mini-GGUF/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf \
    --jinja -ngl 99 -c 32768 --port 8001 \
    --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0
```

## 8. Phases and gates

Same discipline as `LFM25_ROADMAP.md`: nothing lands without the oracle, nothing is called a win without an
order-balanced A/B (`scripts/marginal_ab.sh`, AC power locked).

| phase | deliverable | gate |
|---|---|---|
| P0 | measure H70 and H71 in llama.cpp; run the quality comparison in `../sandbox` | a go/no-go, not code |
| P1 | GGUF load: `inkling2_loop` metadata, all 744 tensors, NVFP4 host dequant to F32 | every tensor's dequant matches llama.cpp's within f32 tolerance, per expert and per pass |
| P2 | prefill-only forward, F32 everywhere, no cache tricks | logits vs the F32 GGUF reference (G1-style), one prompt |
| P3 | decode loop, per-pass KV + ring KV for windowed layers, shortconv state | 32/32 greedy token-identical to mainline (G2-style), passes 2 and 3 included |
| P4 | NVFP4 device kernels, expert cache, CPU/GPU split | oracle holds; tok/s beats mainline llama.cpp on the same file |
| P5 | server: tokenizer, template, reasoning effort, tool calls | alasin runs against it unmodified |

## 9. Pre-registered hypotheses

| id | hypothesis | prediction | gate | kill |
|---|---|---|---|---|
| H70 | **Loop-pass routing locality.** The 3 passes over layers 6–17 largely re-select the same experts, so the 288 core fetches per token collapse onto far fewer distinct expert-layers | distinct core expert-layers per token ≪ 288; cache hit rate at 760 slots ≥ our 71.9% at 2,500 | instrument mainline to dump per-pass expert ids over ≥500 tokens of code and of chat | ✅ **confirmed & landed** (two-tier NVFP4/Q8_0 cache + DSpark live at `9fbe535`) |
| H71 | **NVFP4 unpack is not the bottleneck.** Software NVFP4 unpack on sm_86 and AVX2 reaches the same effective bandwidth class as our Q4_K path | within ~15% of Q4_K GEMV bandwidth | microbench against `microbench_gpu.cu` / `cpu_expert_bench.c` numbers | ✅ **confirmed & landed** (`__byte_perm`/`__dp4a` GPU MMVQ + AVX2 `ncols` dedup kernels in `tuff` at `9fbe535`) |
| H72 | **Windowed layers make 128k cheap.** Ring KV over the 40 windowed applications plus q8_0 on the 8 global ones holds 128k inside the budget in §6 | 128k at ~2.3 GB KV, ≥700 expert slots retained | VRAM accounting + oracle at 128k | ✅ **landed (`H82`+`H85`):** VMM elastic global KV up to 262k + opt-in WHT `q8`/`k8v4` (`1280`/`1024 MiB` global KV at 64k, `706`/`766` pool0 slots, `needle_64k` pass) |

Follow-up optimization hypotheses **H73–H85** (cross-runtime audit of `basalt`, `colibri`, `Strata`, `llama-modchip`, `HyperQwen`, `megakernels`, and `betelgeuse`) are tracked in `PLAN.md`. New Inkling-2 VMM/KV env knobs:
- `TUFF_VMM=0`: disable CUDA VMM globally.
- `INKLING2_MAX_GLOBAL_CTX=<n>`: clamp global context (default `4096`, max `262144`).
- `INKLING2_KV_GROW=0|1`: force/disable VMM elastic global KV (auto-on for `>8192` or quantized KV).
- `INKLING2_PF_LOAN=0|1`: loan expert-pool tail VRAM to chunked prefill (`1` default, `TUFF_PREFILL_CHUNK=4096` default).
- `INKLING2_KV_TYPE=f16|q8|k8v4`: global KV format (`f16` default; `q8`/`k8v4` apply 128-point WHT).
- `INKLING2_DEBUG_SHRINK=<MiB>`: test hook to shrink and regrow the expert pool once after first prefill.

## 10. Deliberately not doing

Vision (`mmproj`). DSpark until P4 holds (its mainline support is an unmerged PR and its format has already
changed once). The variable-loop research sibling `TML-d24-varloop-research` (1–5 passes) — Mini is
fixed-count, and the varying path is `loop.varying = false` here. Unsloth's root GGUF layout. Requantising
the NVFP4 experts, unless H71 forces it.
