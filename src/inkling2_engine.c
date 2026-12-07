#include "inkling2_engine.h"
#include "inkling2_gpu.h"
#include "inkling2_expert_cache.h"
#include "inkling2_cpu_expert.h"
#include "inkling2_dspark.h"
#include "tuff_exact.h"
#include "tuff_moe_dispatch.h"
#include "tuff_moe_router.h"
#include "tuff_prefill_gemm.h"
#include "tuff_prefill_moe.h"
#include "cuda_check.h"
#include <cuda_runtime.h>
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double ink2_prof_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

#ifndef INKLING2_CPU_ADMIT_DEFAULT
#define INKLING2_CPU_ADMIT_DEFAULT 4
#endif

static int fused_mix_enabled(void) {
    static int cached = -1;
    int v = cached;
    if (v < 0) {
        const char *e = getenv("INKLING2_FUSED_MIX");
        v = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
        cached = v;
    }
    return v;
}

static int fused_epilogue_enabled(void) {
    static int cached = -1;
    int v = cached;
    if (v < 0) {
        const char *e = getenv("INKLING2_FUSED_EPILOGUE");
        v = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
        cached = v;
    }
    return v;
}

// main.c owns the logit-capture sink and is not linked into tuff-server, so resolve weakly.
extern int  tuff_logit_capture_is_enabled(void) __attribute__((weak));
extern void tuff_logit_capture(const float *logits, uint32_t n) __attribute__((weak));

static void* db_worker_fn(void *arg);

static int resolve_global_ctx_len(int requested) {
    int cap = 4096;
    const char *env = getenv("INKLING2_MAX_GLOBAL_CTX");
    if (env && *env) {
        int v = atoi(env);
        if (v > 0) cap = v;
    }
    if (cap > 262144) cap = 262144;
    if (requested <= 0) return cap;
    return requested < cap ? requested : cap;
}

static size_t kv_round_up_gran(size_t bytes, size_t gran) {
    if (gran == 0) return bytes;
    return ((bytes + gran - 1) / gran) * gran;
}

int inkling2_kv_ensure(inkling2_engine_t *eng, int need_pos) {
    if (!eng || !eng->kv_elastic) return 0;
    if (need_pos < eng->kv_mapped_pos) return 0;

    int target_pos = need_pos + 256;
    if (target_pos > eng->kv_cap_max) target_pos = eng->kv_cap_max;
    if (target_pos <= need_pos) target_pos = need_pos + 1;
    if (target_pos > eng->kv_cap_max) {
        fprintf(stderr, "[INKLING2] ERROR: context full at pos=%d (cap_max=%d)\n", need_pos, eng->kv_cap_max);
        return -1;
    }

    const int n_kv = (int)eng->model->head_count_kv;
    const size_t gran = eng->kv_vrange.gran;
    const size_t prev_mapped = eng->kv_vrange.mapped_bytes;

    for (int attempt = 0; attempt < 2; ++attempt) {
        int failed = 0;
        for (int p = 0; p < eng->n_kv_planes && !failed; ++p) {
            const inkling2_kv_plane_t *pl = &eng->kv_planes[p];
            size_t len = (size_t)target_pos * pl->row_bytes;
            for (int h = 0; h < n_kv; ++h) {
                size_t off = pl->offset + (size_t)h * pl->head_region_bytes;
                if (tuff_vrange_map_range(&eng->kv_vrange, off, len) != 0) {
                    failed = 1;
                    break;
                }
            }
        }
        if (!failed) {
            int old_pos = eng->kv_mapped_pos;
            int min_pos = eng->kv_cap_max;
            for (int p = 0; p < eng->n_kv_planes; ++p) {
                const inkling2_kv_plane_t *pl = &eng->kv_planes[p];
                size_t len = kv_round_up_gran((size_t)target_pos * pl->row_bytes, gran);
                if (len > pl->head_region_bytes) len = pl->head_region_bytes;
                int p_pos = (int)(len / pl->row_bytes);
                if (p_pos < min_pos) min_pos = p_pos;
            }
            eng->kv_mapped_pos = min_pos;
            if (eng->kv_vrange.mapped_bytes != prev_mapped) {
                fprintf(stderr, "[INKLING2 KV] mapped pos %d -> %d (%.1f / %.1f MiB)\n",
                        old_pos, eng->kv_mapped_pos,
                        (double)eng->kv_vrange.mapped_bytes / 1048576.0,
                        (double)eng->kv_vrange.reserved / 1048576.0);
            }
            return 0;
        }

        if (attempt == 0 && eng->expert_cache) {
            size_t target_total = 0;
            for (int p = 0; p < eng->n_kv_planes; ++p) {
                const inkling2_kv_plane_t *pl = &eng->kv_planes[p];
                size_t len = kv_round_up_gran((size_t)target_pos * pl->row_bytes, gran);
                if (len > pl->head_region_bytes) len = pl->head_region_bytes;
                target_total += (size_t)n_kv * len;
            }
            size_t shortfall = (target_total > eng->kv_vrange.mapped_bytes)
                               ? (target_total - eng->kv_vrange.mapped_bytes)
                               : gran;
            size_t freed = inkling2_expert_cache_release_bytes(eng->expert_cache, shortfall + (64ULL << 20));
            if (freed == 0) break;
        } else {
            break;
        }
    }

    fprintf(stderr, "[INKLING2] ERROR: context full at pos=%d (mapped=%.1f MiB)\n",
            need_pos, (double)eng->kv_vrange.mapped_bytes / 1048576.0);
    return -1;
}

inkling2_engine_t* inkling2_engine_init(inkling2_model_t *model, int max_context_len) {
    if (!model || !model->gpu_prepared) {
        fprintf(stderr, "[INKLING2] ERROR: engine_init called before gpu_prepare\n");
        return NULL;
    }
    if (model->n_slots == 0 || model->n_slots > INKLING2_MAX_SLOTS) {
        fprintf(stderr, "[INKLING2] ERROR: invalid n_slots=%u\n", model->n_slots);
        return NULL;
    }
    if (model->expert_used_count == 0 || model->expert_used_count > 8) {
        fprintf(stderr, "[INKLING2] ERROR: expert_used_count=%u unsupported (expected <= 8)\n",
                model->expert_used_count);
        return NULL;
    }

    inkling2_gpu_init_luts();

    inkling2_engine_t *eng = (inkling2_engine_t *)calloc(1, sizeof(inkling2_engine_t));
    if (!eng) return NULL;
    eng->model = model;
    eng->max_context_len = resolve_global_ctx_len(max_context_len);

    const uint32_t n_embd   = model->embedding_length;
    const uint32_t n_head   = model->head_count;
    const uint32_t n_kv     = model->head_count_kv;
    const uint32_t head_dim = model->head_dim;
    const uint32_t n_rel    = model->relative_length;
    const uint32_t n_conv   = model->shortconv_l_cache;
    const uint32_t n_exp_u  = model->expert_used_count;
    const uint32_t ffn_dim  = model->expert_ffn_length;
    const uint32_t rank     = model->loop_gate_rank;
    const uint32_t vocab_u  = model->vocab_size_unpadded;

    // 1. 48-slot KV cache (40 SWA slots @ sliding_window F16 + 8 global slots @ max_context_len in kv_type)
    int kv_type = INKLING2_KV_F16;
    {
        const char *kt = getenv("INKLING2_KV_TYPE");
        if (kt && *kt) {
            if (strcmp(kt, "q8") == 0 || strcmp(kt, "q8_0") == 0) kv_type = INKLING2_KV_Q8;
            else if (strcmp(kt, "k8v4") == 0) kv_type = INKLING2_KV_K8V4;
        }
    }
    eng->kv_type = kv_type;

    size_t total_kv_bytes = 0;
    size_t k_off[INKLING2_MAX_SLOTS];
    size_t v_off[INKLING2_MAX_SLOTS];
    int kv_grow_env = -1;
    {
        const char *ge = getenv("INKLING2_KV_GROW");
        if (ge && *ge) kv_grow_env = atoi(ge);
    }
    const size_t vmm_gran = tuff_vmm_available() ? tuff_vmm_granularity() : 0;
    const size_t f16_row_bytes = (size_t)head_dim * sizeof(uint16_t);
    int use_elastic_kv = (vmm_gran > 0 &&
                          ((kv_type != INKLING2_KV_F16) ||
                           (kv_grow_env != 0 && (eng->max_context_len > 8192 || kv_grow_env == 1)))) ? 1 : 0;

    if (use_elastic_kv) {
        const size_t k_row_b  = (kv_type == INKLING2_KV_F16) ? f16_row_bytes : (size_t)head_dim;
        const size_t ks_row_b = (kv_type == INKLING2_KV_F16) ? 0u : sizeof(uint16_t);
        const size_t v_row_b  = (kv_type == INKLING2_KV_F16) ? f16_row_bytes
                              : (kv_type == INKLING2_KV_Q8)  ? (size_t)head_dim
                              : (size_t)(head_dim / 2);
        const size_t vs_row_b = (kv_type == INKLING2_KV_F16) ? 0u
                              : (kv_type == INKLING2_KV_Q8)  ? sizeof(uint16_t)
                              : 4u * sizeof(uint16_t);
        const size_t min_row_b = (ks_row_b > 0) ? ks_row_b : f16_row_bytes;
        const size_t pos_step  = vmm_gran / min_row_b;
        const int cap_max = (int)(((size_t)eng->max_context_len + pos_step - 1) / pos_step * pos_step);

        const size_t k_head_reg  = kv_round_up_gran((size_t)cap_max * k_row_b, vmm_gran);
        const size_t ks_head_reg = ks_row_b ? kv_round_up_gran((size_t)cap_max * ks_row_b, vmm_gran) : 0u;
        const size_t v_head_reg  = kv_round_up_gran((size_t)cap_max * v_row_b, vmm_gran);
        const size_t vs_head_reg = vs_row_b ? kv_round_up_gran((size_t)cap_max * vs_row_b, vmm_gran) : 0u;

        size_t swa_bytes = 0;
        size_t global_off = 0;
        int n_planes = 0;
        int gk_pl[INKLING2_MAX_SLOTS], gks_pl[INKLING2_MAX_SLOTS];
        int gv_pl[INKLING2_MAX_SLOTS], gvs_pl[INKLING2_MAX_SLOTS];
        for (uint32_t il = 0; il < model->n_slots; ++il) {
            int phys = inkling2_layer_phys(model, (int)il);
            if (model->layers[phys].is_swa) {
                int cap = (int)model->sliding_window;
                eng->kv_cap[il] = cap;
                size_t slot_bytes = ALIGN256((size_t)n_kv * (size_t)cap * f16_row_bytes);
                k_off[il] = swa_bytes; swa_bytes += slot_bytes;
                v_off[il] = swa_bytes; swa_bytes += slot_bytes;
                gk_pl[il] = gks_pl[il] = gv_pl[il] = gvs_pl[il] = -1;
            } else {
                eng->kv_cap[il] = cap_max;
                gk_pl[il] = n_planes;
                eng->kv_planes[n_planes++] = (inkling2_kv_plane_t){ global_off, k_head_reg, k_row_b };
                global_off += (size_t)n_kv * k_head_reg;
                if (ks_row_b > 0) {
                    gks_pl[il] = n_planes;
                    eng->kv_planes[n_planes++] = (inkling2_kv_plane_t){ global_off, ks_head_reg, ks_row_b };
                    global_off += (size_t)n_kv * ks_head_reg;
                } else {
                    gks_pl[il] = -1;
                }
                gv_pl[il] = n_planes;
                eng->kv_planes[n_planes++] = (inkling2_kv_plane_t){ global_off, v_head_reg, v_row_b };
                global_off += (size_t)n_kv * v_head_reg;
                if (vs_row_b > 0) {
                    gvs_pl[il] = n_planes;
                    eng->kv_planes[n_planes++] = (inkling2_kv_plane_t){ global_off, vs_head_reg, vs_row_b };
                    global_off += (size_t)n_kv * vs_head_reg;
                } else {
                    gvs_pl[il] = -1;
                }
            }
        }
        if (tuff_vrange_reserve(&eng->kv_vrange, global_off) == 0) {
            eng->kv_elastic   = 1;
            eng->kv_cap_max   = cap_max;
            eng->kv_mapped_pos = 0;
            eng->n_kv_planes  = n_planes;
            CUDA_CHECK(cudaMalloc(&eng->d_kv_pool, swa_bytes));
            CUDA_CHECK(cudaMemset(eng->d_kv_pool, 0, swa_bytes));
            for (uint32_t il = 0; il < model->n_slots; ++il) {
                if (gk_pl[il] < 0) {
                    eng->d_k_slots[il] = (char *)eng->d_kv_pool + k_off[il];
                    eng->d_v_slots[il] = (char *)eng->d_kv_pool + v_off[il];
                } else {
                    eng->d_k_slots[il] = tuff_vrange_ptr(&eng->kv_vrange, eng->kv_planes[gk_pl[il]].offset);
                    eng->d_v_slots[il] = tuff_vrange_ptr(&eng->kv_vrange, eng->kv_planes[gv_pl[il]].offset);
                    if (gks_pl[il] >= 0) eng->d_k_scale_slots[il] = tuff_vrange_ptr(&eng->kv_vrange, eng->kv_planes[gks_pl[il]].offset);
                    if (gvs_pl[il] >= 0) eng->d_v_scale_slots[il] = tuff_vrange_ptr(&eng->kv_vrange, eng->kv_planes[gvs_pl[il]].offset);
                }
            }
            if (inkling2_kv_ensure(eng, 0) != 0) {
                inkling2_engine_free(eng);
                return NULL;
            }
            total_kv_bytes = swa_bytes + eng->kv_vrange.mapped_bytes;
        } else {
            use_elastic_kv = 0;
        }
    }
    if (!use_elastic_kv) {
        for (uint32_t il = 0; il < model->n_slots; ++il) {
            int phys = inkling2_layer_phys(model, (int)il);
            int cap  = model->layers[phys].is_swa ? (int)model->sliding_window : eng->max_context_len;
            eng->kv_cap[il] = cap;
            size_t slot_bytes = ALIGN256((size_t)n_kv * (size_t)cap * f16_row_bytes);
            k_off[il] = total_kv_bytes;
            total_kv_bytes += slot_bytes;
            v_off[il] = total_kv_bytes;
            total_kv_bytes += slot_bytes;
        }
        CUDA_CHECK(cudaMalloc(&eng->d_kv_pool, total_kv_bytes));
        CUDA_CHECK(cudaMemset(eng->d_kv_pool, 0, total_kv_bytes));
        for (uint32_t il = 0; il < model->n_slots; ++il) {
            eng->d_k_slots[il] = (char *)eng->d_kv_pool + k_off[il];
            eng->d_v_slots[il] = (char *)eng->d_kv_pool + v_off[il];
        }
    }

    // 2. 48-slot F32 shortconv history [n_slots, sconv_channels, n_conv - 1]
    size_t conv_bytes = (size_t)model->n_slots * model->sconv_channels * (n_conv - 1) * sizeof(float);
    CUDA_CHECK(cudaMalloc((void **)&eng->d_conv_state, conv_bytes));
    CUDA_CHECK(cudaMemset(eng->d_conv_state, 0, conv_bytes));

    // 3. Device scratch buffers
    CUDA_CHECK(cudaMalloc((void **)&eng->d_cur,          (size_t)n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_inpSA,        (size_t)n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_ffn_inp,      (size_t)n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_prelude,      (size_t)n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_bank_out,     (size_t)n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_blocks,       (size_t)INKLING2_MAX_BLOCKS_HIST * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_bank,         (size_t)INKLING2_MAX_BLOCKS_HIST * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_messages,     (size_t)4 * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_mixed,        (size_t)4 * n_embd * sizeof(float)));
    for (int j = 0; j < 3; ++j) {
        CUDA_CHECK(cudaMalloc((void **)&eng->d_inp[j],   (size_t)n_embd * sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc((void **)&eng->d_norm_x,       (size_t)n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_q,            (size_t)n_head * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_k,            (size_t)n_kv   * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_v,            (size_t)n_kv   * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_r,            (size_t)n_head * n_rel    * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_k_dyn,        (size_t)n_conv * n_kv     * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_v_dyn,        (size_t)n_conv * n_kv     * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_sinks,        (size_t)n_head * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_gate,         (size_t)n_head * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_attn_out,     (size_t)n_head * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_tmp,          (size_t)n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_ctrl_scratch, ((size_t)2 * n_embd + rank) * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_mix_scratch,  (size_t)(32 + 4 * 32) * sizeof(float)));

    // MoE scratch
    const size_t q_dim_max = (size_t)n_head * head_dim;
    const size_t xq8_dim   = q_dim_max > n_embd ? q_dim_max : n_embd;
    const size_t max_exp   = n_exp_u > 8 ? n_exp_u : 8;
    CUDA_CHECK(cudaMalloc((void **)&eng->d_topk_ids, (size_t)n_exp_u * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_topk_w,   (size_t)n_exp_u * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_moe_act,  (size_t)n_exp_u * ffn_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_moe_act_q8,        (max_exp * ffn_dim / 32) * 36));
    CUDA_CHECK(cudaMalloc(&eng->d_xq8,               (xq8_dim / 32) * 36));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_moe_out,  (size_t)n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_cpu_out,  (size_t)n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_has_cpu,  sizeof(int)));
    CUDA_CHECK(cudaMemset(eng->d_has_cpu, 0, sizeof(int)));
    eng->d_has_cpu_val = 0;

    // Output & argmax scratch
    size_t grid_blocks = ((size_t)vocab_u + 255) / 256;
    CUDA_CHECK(cudaMalloc((void **)&eng->d_logits,     (size_t)vocab_u * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_block_max,  grid_blocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_block_idx,  grid_blocks * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_best_token, sizeof(int)));

    // Device scalar params (updated per token before layer graphs)
    CUDA_CHECK(cudaMalloc((void **)&eng->d_pos, sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_tau, sizeof(float)));

    // Pinned host buffers
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_pos,      sizeof(int)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_tau,      sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_one,      sizeof(int)));
    *eng->h_one = 1;
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_topk_ids, (size_t)n_exp_u * sizeof(int)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_topk_w,   (size_t)n_exp_u * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_slots,    (size_t)n_exp_u * sizeof(int)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_embd,     (size_t)n_embd  * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_norm_x,   (size_t)n_embd  * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_cpu_out,  (size_t)n_embd  * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_logits,   (size_t)vocab_u * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_best,     sizeof(int)));

    // 3b. Lockstep batch scratch buffers (up to INKLING2_MAX_BATCH = 8 columns)
    const size_t B = (size_t)INKLING2_MAX_BATCH;
    const size_t batch_exp = B * max_exp;
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_cur,          B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_inpSA,        B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_ffn_inp,      B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_prelude,      B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_bank_out,     B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_blocks,       (size_t)INKLING2_MAX_BLOCKS_HIST * B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_bank,         (size_t)INKLING2_MAX_BLOCKS_HIST * B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_messages,     (size_t)4 * B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_mixed,        (size_t)4 * B * n_embd * sizeof(float)));
    for (int j = 0; j < 3; ++j) {
        CUDA_CHECK(cudaMalloc((void **)&eng->d_b_inp[j],   B * n_embd * sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_norm_x,       B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_q,            B * n_head * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_k,            B * n_kv   * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_v,            B * n_kv   * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_r,            B * n_head * n_rel    * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_k_dyn,        B * n_conv * n_kv     * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_v_dyn,        B * n_conv * n_kv     * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_sinks,        B * n_head * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_gate,         B * n_head * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_attn_out,     B * n_head * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_tmp,          B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_ctrl_scratch, B * ((size_t)2 * n_embd + rank) * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_mix_scratch,  B * (size_t)(32 + 4 * 32) * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_tau,          B * sizeof(float)));

    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_topk_ids,     B * n_exp_u * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_topk_w,       B * n_exp_u * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_moe_act,      batch_exp * ffn_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&eng->d_b_moe_act_q8,            (batch_exp * ffn_dim / 32) * 36));
    CUDA_CHECK(cudaMalloc(&eng->d_b_xq8,                   B * (xq8_dim / 32) * 36));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_moe_out,      B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_cpu_out,      B * n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_has_cpu,      sizeof(int)));
    CUDA_CHECK(cudaMemset(eng->d_b_has_cpu, 0, sizeof(int)));
    eng->d_b_has_cpu_val = 0;

    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_logits,       B * vocab_u * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_block_max,    B * grid_blocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_block_idx,    B * grid_blocks * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&eng->d_b_best,         B * sizeof(int)));

    CUDA_CHECK(cudaMalloc((void **)&eng->d_conv_snap,      B * conv_bytes));

    CUDA_CHECK(cudaMallocHost((void **)&eng->h_b_embd,     B * n_embd  * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_b_tau,      B * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_b_topk_ids, B * n_exp_u * sizeof(int)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_b_topk_w,   B * n_exp_u * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_b_norm_x,   B * n_embd  * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_b_cpu_out,  B * n_embd  * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_b_best,     B * sizeof(int)));
    CUDA_CHECK(cudaMallocHost((void **)&eng->h_b_logits,   B * vocab_u * sizeof(float)));

    CUDA_CHECK(cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking));
    const char *no_graphs = getenv("INKLING2_NO_GRAPHS");
    const int graphs_allowed = !(no_graphs && *no_graphs && strcmp(no_graphs, "0") != 0);
    eng->use_graphs = (!tuff_exact() && graphs_allowed) ? 1 : 0;

    const char *db_env = getenv("INKLING2_DOORBELL");
    const int db_want = (db_env && *db_env) ? (atoi(db_env) != 0 ? 1 : 0) : 0;
    eng->use_doorbell = (graphs_allowed && db_want) ? 1 : 0;

    // Sampler defaults
    eng->sampler_params = sampler_params_default();
    sampler_init(&eng->sampler, &eng->sampler_params, (int32_t)vocab_u);

    // Initialize optional DSpark drafter BEFORE expert_cache_create so it reserves VRAM first
    const char *dspark_path = getenv("TUFF_DSPARK");
    if (!dspark_path || !*dspark_path) dspark_path = getenv("TUFF_DFLASH");
    if (dspark_path && *dspark_path && strcmp(dspark_path, "none") != 0 && !tuff_exact()) {
        if (inkling2_dspark_init(dspark_path, model, eng->max_context_len, eng->stream) != 0) {
            fprintf(stderr, "[INKLING2] WARNING: DSpark init failed for '%s'\n", dspark_path);
        }
    }

    // 4. Create CPU expert evaluator & VRAM expert cache LAST so cache claims remaining VRAM
    const char *ad = getenv("INKLING2_CPU_MISS_ADMIT");
    eng->cpu_admit = (ad && *ad) ? atoi(ad) : INKLING2_CPU_ADMIT_DEFAULT;
    if (eng->cpu_admit < 0) eng->cpu_admit = 0;

    eng->cpu_expert = inkling2_cpu_expert_create(0, (int)n_embd, (int)ffn_dim);
    if (!eng->cpu_expert) {
        inkling2_engine_free(eng);
        return NULL;
    }

    eng->expert_cache = inkling2_expert_cache_create(model);
    if (!eng->expert_cache) {
        inkling2_engine_free(eng);
        return NULL;
    }

    if (eng->use_doorbell) {
        if (model->block_count > INKLING2_DB_MAX_LAYERS || model->n_slots > INKLING2_DB_MAX_SLOTS) {
            fprintf(stderr, "[INKLING2] WARNING: model layers=%u slots=%u exceed doorbell caps; disabling doorbell\n",
                    model->block_count, model->n_slots);
            eng->use_doorbell = 0;
        } else {
            CUDA_CHECK(cudaHostAlloc((void **)&eng->h_bell, sizeof(inkling2_doorbell_t), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer((void **)&eng->d_bell, eng->h_bell, 0));
            memset(eng->h_bell, 0, sizeof(inkling2_doorbell_t));

            CUDA_CHECK(cudaHostAlloc((void **)&eng->h_bell_x, (size_t)INKLING2_MAX_BATCH * n_embd * sizeof(float),
                                     cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer((void **)&eng->d_bell_x, eng->h_bell_x, 0));

            CUDA_CHECK(cudaHostAlloc((void **)&eng->h_bell_out, (size_t)INKLING2_MAX_BATCH * n_embd * sizeof(float),
                                     cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer((void **)&eng->d_bell_out, eng->h_bell_out, 0));

            CUDA_CHECK(cudaMalloc((void **)&eng->d_seq_dev, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(eng->d_seq_dev, 0, sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc((void **)&eng->d_db_plan, sizeof(inkling2_db_plan_t)));
            CUDA_CHECK(cudaMemset(eng->d_db_plan, 0, sizeof(inkling2_db_plan_t)));
            CUDA_CHECK(cudaMalloc((void **)&eng->d_slot_of,
                                  (size_t)model->block_count * model->expert_count * sizeof(int32_t)));

            inkling2_db_layer_pool_t h_pools[INKLING2_DB_MAX_LAYERS];
            memset(h_pools, 0, sizeof(h_pools));
            for (uint32_t l = 0; l < model->block_count; ++l) {
                void *d_gu_base = NULL, *d_dn_base = NULL;
                size_t gu_st = 0, dn_st = 0;
                inkling2_expert_cache_pool_info(eng->expert_cache, (int)l,
                                                &d_gu_base, &d_dn_base, &gu_st, &dn_st);
                h_pools[l].d_pool_gu    = (const char *)d_gu_base;
                h_pools[l].d_pool_down  = (const char *)d_dn_base;
                h_pools[l].gu_stride    = gu_st;
                h_pools[l].down_stride  = dn_st;
                h_pools[l].d_scale_gu   = (const float *)model->layers[l].ffn_gate_up_exps_scale.dev;
                h_pools[l].d_scale_down = (const float *)model->layers[l].ffn_down_exps_scale.dev;
            }
            CUDA_CHECK(cudaMalloc((void **)&eng->d_layer_pools,
                                  (size_t)model->block_count * sizeof(inkling2_db_layer_pool_t)));
            CUDA_CHECK(cudaMemcpy(eng->d_layer_pools, h_pools,
                                  (size_t)model->block_count * sizeof(inkling2_db_layer_pool_t),
                                  cudaMemcpyHostToDevice));

            const char *to_env = getenv("INKLING2_DOORBELL_TIMEOUT_MS");
            long to_ms = (to_env && *to_env) ? atol(to_env) : 5000L;
            if (to_ms < 100L) to_ms = 100L;
            eng->db_watchdog_ns = (uint64_t)to_ms * 1000000ULL;

            if (pthread_mutex_init(&eng->db_mu, NULL) != 0 ||
                pthread_cond_init(&eng->db_cv, NULL) != 0) {
                fprintf(stderr, "[INKLING2] ERROR: failed to init doorbell mutex/cond\n");
                inkling2_engine_free(eng);
                return NULL;
            }
            eng->db_sync_init = 1;
            if (pthread_create(&eng->db_thread, NULL, db_worker_fn, eng) != 0) {
                fprintf(stderr, "[INKLING2] ERROR: failed to spawn doorbell worker thread\n");
                inkling2_engine_free(eng);
                return NULL;
            }
            eng->db_running = 1;
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    fprintf(stderr,
            "[INKLING2] Engine ready: global_ctx=%d, KV=%.1f MiB, conv=%.1f MiB, cpu_threads=%d, "
            "cache_slots=(nvfp4=%d, q8=%d), doorbell=%d\n",
            eng->max_context_len,
            (double)total_kv_bytes / (1024.0 * 1024.0),
            (double)conv_bytes / (1024.0 * 1024.0),
            inkling2_cpu_expert_threads(eng->cpu_expert),
            inkling2_expert_cache_nvfp4_slots(eng->expert_cache),
            inkling2_expert_cache_q8_slots(eng->expert_cache),
            eng->use_doorbell);
    return eng;
}

void inkling2_engine_free(inkling2_engine_t *eng) {
    if (!eng) return;
    if (eng->h_bell) {
        __atomic_store_n(&eng->h_bell->abort, 1u, __ATOMIC_RELEASE);
    }
    if (eng->stream) {
        cudaStreamSynchronize(eng->stream);
        inkling2_gpu_set_stream(0);
    }

    if (eng->db_running) {
        pthread_mutex_lock(&eng->db_mu);
        __atomic_store_n(&eng->db_stop, 1, __ATOMIC_RELEASE);
        pthread_cond_broadcast(&eng->db_cv);
        pthread_mutex_unlock(&eng->db_mu);
        pthread_join(eng->db_thread, NULL);
        eng->db_running = 0;
    }
    if (eng->db_sync_init) {
        pthread_cond_destroy(&eng->db_cv);
        pthread_mutex_destroy(&eng->db_mu);
        eng->db_sync_init = 0;
    }

    for (int ex = 0; ex < 2; ++ex) {
        if (eng->doorbell_captured[ex] && eng->doorbell_graphs[ex]) {
            cudaGraphExecDestroy(eng->doorbell_graphs[ex]);
        }
        for (int nc = 0; nc <= INKLING2_MAX_BATCH; ++nc) {
            if (eng->batch_doorbell_captured[ex][nc] && eng->batch_doorbell_graphs[ex][nc]) {
                cudaGraphExecDestroy(eng->batch_doorbell_graphs[ex][nc]);
            }
        }
    }

    for (int i = 0; i < INKLING2_MAX_SLOTS; ++i) {
        if (eng->pre_moe_captured[i] && eng->pre_moe_graphs[i]) {
            cudaGraphExecDestroy(eng->pre_moe_graphs[i]);
        }
        if (eng->post_moe_captured[i] && eng->post_moe_graphs[i]) {
            cudaGraphExecDestroy(eng->post_moe_graphs[i]);
        }
    }
    for (int nc = 0; nc <= INKLING2_MAX_BATCH; ++nc) {
        for (int i = 0; i < INKLING2_MAX_SLOTS; ++i) {
            if (eng->batch_pre_moe_captured[nc][i] && eng->batch_pre_moe_graphs[nc][i]) {
                cudaGraphExecDestroy(eng->batch_pre_moe_graphs[nc][i]);
            }
            if (eng->batch_post_moe_captured[nc][i] && eng->batch_post_moe_graphs[nc][i]) {
                cudaGraphExecDestroy(eng->batch_post_moe_graphs[nc][i]);
            }
        }
    }

    inkling2_expert_cache_free(eng->expert_cache);
    inkling2_cpu_expert_free(eng->cpu_expert);
    inkling2_dspark_free();
    sampler_free(&eng->sampler);

    if (eng->d_kv_pool)      cudaFree(eng->d_kv_pool);
    if (eng->kv_elastic)     tuff_vrange_free(&eng->kv_vrange);
    if (eng->d_conv_state)   cudaFree(eng->d_conv_state);
    if (eng->d_cur)          cudaFree(eng->d_cur);
    if (eng->d_inpSA)        cudaFree(eng->d_inpSA);
    if (eng->d_ffn_inp)      cudaFree(eng->d_ffn_inp);
    if (eng->d_prelude)      cudaFree(eng->d_prelude);
    if (eng->d_bank_out)     cudaFree(eng->d_bank_out);
    if (eng->d_blocks)       cudaFree(eng->d_blocks);
    if (eng->d_bank)         cudaFree(eng->d_bank);
    if (eng->d_messages)     cudaFree(eng->d_messages);
    if (eng->d_mixed)        cudaFree(eng->d_mixed);
    for (int j = 0; j < 3; ++j) {
        if (eng->d_inp[j])   cudaFree(eng->d_inp[j]);
    }
    if (eng->d_norm_x)       cudaFree(eng->d_norm_x);
    if (eng->d_q)            cudaFree(eng->d_q);
    if (eng->d_k)            cudaFree(eng->d_k);
    if (eng->d_v)            cudaFree(eng->d_v);
    if (eng->d_r)            cudaFree(eng->d_r);
    if (eng->d_k_dyn)        cudaFree(eng->d_k_dyn);
    if (eng->d_v_dyn)        cudaFree(eng->d_v_dyn);
    if (eng->d_sinks)        cudaFree(eng->d_sinks);
    if (eng->d_gate)         cudaFree(eng->d_gate);
    if (eng->d_attn_out)     cudaFree(eng->d_attn_out);
    if (eng->d_tmp)          cudaFree(eng->d_tmp);
    if (eng->d_ctrl_scratch) cudaFree(eng->d_ctrl_scratch);
    if (eng->d_mix_scratch)  cudaFree(eng->d_mix_scratch);

    if (eng->d_topk_ids)     cudaFree(eng->d_topk_ids);
    if (eng->d_topk_w)       cudaFree(eng->d_topk_w);
    if (eng->d_moe_act)      cudaFree(eng->d_moe_act);
    if (eng->d_moe_act_q8)   cudaFree(eng->d_moe_act_q8);
    if (eng->d_xq8)          cudaFree(eng->d_xq8);
    if (eng->d_moe_out)      cudaFree(eng->d_moe_out);
    if (eng->d_cpu_out)      cudaFree(eng->d_cpu_out);
    if (eng->d_has_cpu)      cudaFree(eng->d_has_cpu);

    if (eng->d_logits)       cudaFree(eng->d_logits);
    if (eng->d_block_max)    cudaFree(eng->d_block_max);
    if (eng->d_block_idx)    cudaFree(eng->d_block_idx);
    if (eng->d_best_token)   cudaFree(eng->d_best_token);

    if (eng->d_pos)          cudaFree(eng->d_pos);
    if (eng->d_tau)          cudaFree(eng->d_tau);

    if (eng->h_pos)          cudaFreeHost(eng->h_pos);
    if (eng->h_tau)          cudaFreeHost(eng->h_tau);
    if (eng->h_one)          cudaFreeHost(eng->h_one);
    if (eng->h_topk_ids)     cudaFreeHost(eng->h_topk_ids);
    if (eng->h_topk_w)       cudaFreeHost(eng->h_topk_w);
    if (eng->h_slots)        cudaFreeHost(eng->h_slots);
    if (eng->h_embd)         cudaFreeHost(eng->h_embd);
    if (eng->h_norm_x)       cudaFreeHost(eng->h_norm_x);
    if (eng->h_cpu_out)      cudaFreeHost(eng->h_cpu_out);
    if (eng->h_logits)       cudaFreeHost(eng->h_logits);
    if (eng->h_best)         cudaFreeHost(eng->h_best);

    if (eng->d_b_cur)          cudaFree(eng->d_b_cur);
    if (eng->d_b_inpSA)        cudaFree(eng->d_b_inpSA);
    if (eng->d_b_ffn_inp)      cudaFree(eng->d_b_ffn_inp);
    if (eng->d_b_prelude)      cudaFree(eng->d_b_prelude);
    if (eng->d_b_bank_out)     cudaFree(eng->d_b_bank_out);
    if (eng->d_b_blocks)       cudaFree(eng->d_b_blocks);
    if (eng->d_b_bank)         cudaFree(eng->d_b_bank);
    if (eng->d_b_messages)     cudaFree(eng->d_b_messages);
    if (eng->d_b_mixed)        cudaFree(eng->d_b_mixed);
    for (int j = 0; j < 3; ++j) {
        if (eng->d_b_inp[j])   cudaFree(eng->d_b_inp[j]);
    }
    if (eng->d_b_norm_x)       cudaFree(eng->d_b_norm_x);
    if (eng->d_b_q)            cudaFree(eng->d_b_q);
    if (eng->d_b_k)            cudaFree(eng->d_b_k);
    if (eng->d_b_v)            cudaFree(eng->d_b_v);
    if (eng->d_b_r)            cudaFree(eng->d_b_r);
    if (eng->d_b_k_dyn)        cudaFree(eng->d_b_k_dyn);
    if (eng->d_b_v_dyn)        cudaFree(eng->d_b_v_dyn);
    if (eng->d_b_sinks)        cudaFree(eng->d_b_sinks);
    if (eng->d_b_gate)         cudaFree(eng->d_b_gate);
    if (eng->d_b_attn_out)     cudaFree(eng->d_b_attn_out);
    if (eng->d_b_tmp)          cudaFree(eng->d_b_tmp);
    if (eng->d_b_ctrl_scratch) cudaFree(eng->d_b_ctrl_scratch);
    if (eng->d_b_mix_scratch)  cudaFree(eng->d_b_mix_scratch);
    if (eng->d_b_tau)          cudaFree(eng->d_b_tau);

    if (eng->d_b_topk_ids)     cudaFree(eng->d_b_topk_ids);
    if (eng->d_b_topk_w)       cudaFree(eng->d_b_topk_w);
    if (eng->d_b_moe_act)      cudaFree(eng->d_b_moe_act);
    if (eng->d_b_moe_act_q8)   cudaFree(eng->d_b_moe_act_q8);
    if (eng->d_b_xq8)          cudaFree(eng->d_b_xq8);
    if (eng->d_b_moe_out)      cudaFree(eng->d_b_moe_out);
    if (eng->d_b_cpu_out)      cudaFree(eng->d_b_cpu_out);
    if (eng->d_b_has_cpu)      cudaFree(eng->d_b_has_cpu);

    if (eng->d_b_logits)       cudaFree(eng->d_b_logits);
    if (eng->d_b_block_max)    cudaFree(eng->d_b_block_max);
    if (eng->d_b_block_idx)    cudaFree(eng->d_b_block_idx);
    if (eng->d_b_best)         cudaFree(eng->d_b_best);
    if (eng->d_conv_snap)      cudaFree(eng->d_conv_snap);

    if (eng->h_b_embd)         cudaFreeHost(eng->h_b_embd);
    if (eng->h_b_tau)          cudaFreeHost(eng->h_b_tau);
    if (eng->h_b_topk_ids)     cudaFreeHost(eng->h_b_topk_ids);
    if (eng->h_b_topk_w)       cudaFreeHost(eng->h_b_topk_w);
    if (eng->h_b_norm_x)       cudaFreeHost(eng->h_b_norm_x);
    if (eng->h_b_cpu_out)      cudaFreeHost(eng->h_b_cpu_out);
    if (eng->h_b_best)         cudaFreeHost(eng->h_b_best);
    if (eng->h_b_logits)       cudaFreeHost(eng->h_b_logits);

    if (eng->d_layer_pools)    cudaFree(eng->d_layer_pools);
    if (eng->d_slot_of)        cudaFree(eng->d_slot_of);
    if (eng->d_seq_dev)        cudaFree(eng->d_seq_dev);
    if (eng->d_db_plan)        cudaFree(eng->d_db_plan);
    if (eng->h_bell)           cudaFreeHost(eng->h_bell);
    if (eng->h_bell_x)         cudaFreeHost(eng->h_bell_x);
    if (eng->h_bell_out)       cudaFreeHost(eng->h_bell_out);

    if (eng->stream)         cudaStreamDestroy(eng->stream);
    free(eng);
}

void inkling2_engine_set_sampler(inkling2_engine_t *eng, const sampler_params_t *params) {
    if (!eng || !params) return;
    eng->sampler_params = *params;
    sampler_free(&eng->sampler);
    sampler_init(&eng->sampler, &eng->sampler_params, (int32_t)eng->model->vocab_size_unpadded);
}

// Helper: mix(d_blocks[0..n_blocks-1], d_cur, d_query) -> d_out
static void run_mix_blocks(
        inkling2_engine_t *eng,
        const float       *d_base_blocks,
        int                n_blocks,
        const float       *d_cur,
        const float       *d_query,
        float             *d_out,
        int                n_queries) {
    const int n_embd = (int)eng->model->embedding_length;
    const float *ptrs[INKLING2_MAX_BLOCKS_HIST + 1];
    for (int i = 0; i < n_blocks; ++i) {
        ptrs[i] = d_base_blocks + (size_t)i * n_embd;
    }
    ptrs[n_blocks] = d_cur;
    inkling2_mix_blocks_f32(ptrs, n_blocks + 1, d_query, d_out, eng->d_mix_scratch,
                            n_embd, n_queries, eng->model->rms_eps);
}

static void run_mix_fused(
        inkling2_engine_t  *eng,
        const float        *d_base_blocks,
        int                 n_blocks,
        const float        *d_last_a,
        const float        *d_last_b,
        float              *d_last_out,
        const float        *d_query,
        const float *const *h_norm_w,
        float *const       *h_norm_out,
        void               *d_xq8,
        int                 n_queries) {
    const int n_embd = (int)eng->model->embedding_length;
    const float *ptrs[INKLING2_MAX_BLOCKS_HIST + 1];
    for (int i = 0; i < n_blocks; ++i) {
        ptrs[i] = d_base_blocks + (size_t)i * n_embd;
    }
    ptrs[n_blocks] = d_last_a;
    inkling2_mix_rmsnorm_q8_1_f32(
        ptrs, n_blocks + 1, d_last_b ? d_last_a : NULL, d_last_b, d_last_out,
        d_query, h_norm_w, h_norm_out, d_xq8, n_embd, n_queries, eng->model->rms_eps);
}

static void run_moe_ffn_exec(inkling2_engine_t *eng, int phys_layer) {
    const inkling2_model_t *m = eng->model;
    const inkling2_layer_t *L = &m->layers[phys_layer];
    const int n_embd  = (int)m->embedding_length;
    const int ffn_dim = (int)m->expert_ffn_length;
    const int k_used  = (int)m->expert_used_count;
    cudaStream_t stream = eng->stream;

    // 1. Cache lookup (makes `stream` wait on pending upload events for hit slots)
    inkling2_expert_cache_t *ec = eng->expert_cache;
    unsigned miss_mask = inkling2_expert_cache_lookup_cpu(
        ec, phys_layer, eng->h_topk_ids, k_used, eng->h_slots, stream);

    const float *scale_gu_arr   = (const float *)L->ffn_gate_up_exps_scale.data;
    const float *scale_down_arr = (const float *)L->ffn_down_exps_scale.data;

    const void *hit_gu[8], *hit_dn[8];
    float       hit_s_gu[8], hit_s_dn[8], hit_w[8];
    int         n_hits = 0;

    const void *miss_gu[8], *miss_dn[8];
    float       miss_s_gu[8], miss_s_dn[8], miss_w[8];
    int         miss_ids[8];
    int         n_miss = 0;

    for (int k = 0; k < k_used; ++k) {
        const int eid = eng->h_topk_ids[k];
        const float s_gu = scale_gu_arr   ? scale_gu_arr[eid]   : 1.0f;
        const float s_dn = scale_down_arr ? scale_down_arr[eid] : 1.0f;
        const float w    = eng->h_topk_w[k];

        if (eng->h_slots[k] >= 0) {
            void *d_gu = NULL, *d_dn = NULL;
            inkling2_expert_cache_slot_ptrs(ec, phys_layer, eng->h_slots[k], &d_gu, &d_dn);
            hit_gu[n_hits]   = d_gu;
            hit_dn[n_hits]   = d_dn;
            hit_s_gu[n_hits] = s_gu;
            hit_s_dn[n_hits] = s_dn;
            hit_w[n_hits]    = w;
            n_hits++;
        } else {
            const void *h_gu = NULL, *h_dn = NULL;
            inkling2_expert_cache_host_ptrs(ec, phys_layer, eid, &h_gu, &h_dn);
            miss_gu[n_miss]   = h_gu;
            miss_dn[n_miss]   = h_dn;
            miss_s_gu[n_miss] = s_gu;
            miss_s_dn[n_miss] = s_dn;
            miss_w[n_miss]    = w;
            miss_ids[n_miss]  = eid;
            n_miss++;
        }
    }

    // 2. Launch GPU hit experts asynchronously on `stream` (d_xq8 already quantized in pre-MoE graph)
    const ggml_type_t exps_type = (ggml_type_t)L->ffn_gate_up_exps.info.type;
    if (tuff_exact()) {
        inkling2_hit_experts_eval(
            (int)exps_type,
            eng->d_norm_x,
            n_hits,
            hit_gu,
            hit_dn,
            hit_s_gu,
            hit_s_dn,
            hit_w,
            eng->d_moe_act,
            eng->d_moe_out,
            n_embd,
            ffn_dim,
            m->situ_beta,
            m->situ_linear_beta);
    } else {
        inkling2_hit_experts_eval_q8_1(
            (int)exps_type,
            eng->d_norm_x,
            eng->d_xq8,
            n_hits,
            hit_gu,
            hit_dn,
            hit_s_gu,
            hit_s_dn,
            hit_w,
            eng->d_moe_act,
            eng->d_moe_act_q8,
            eng->d_moe_out,
            n_embd,
            ffn_dim,
            m->situ_beta,
            m->situ_linear_beta);
    }

    // 3. Concurrently evaluate CPU miss experts and merge onto `d_moe_out`
    if (miss_mask != 0 && n_miss > 0) {
        inkling2_cpu_expert_eval(
            eng->cpu_expert,
            exps_type,
            n_embd,
            ffn_dim,
            m->situ_beta,
            m->situ_linear_beta,
            eng->h_norm_x,
            n_miss,
            miss_gu,
            miss_dn,
            miss_s_gu,
            miss_s_dn,
            miss_w,
            eng->h_cpu_out);
        CUDA_CHECK(cudaMemcpyAsync(eng->d_cpu_out, eng->h_cpu_out, (size_t)n_embd * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        if (fused_epilogue_enabled()) {
            if (!eng->d_has_cpu_val) {
                CUDA_CHECK(cudaMemcpyAsync(eng->d_has_cpu, eng->h_one, sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
                eng->d_has_cpu_val = 1;
            }
        } else {
            inkling2_add_vec_f32(eng->d_moe_out, eng->d_cpu_out, eng->d_moe_out, n_embd);
        }

        // 4. Admit missed experts asynchronously on copy_stream
        inkling2_expert_cache_admit(ec, phys_layer, miss_ids, n_miss, eng->cpu_admit);
    } else if (fused_epilogue_enabled() && eng->d_has_cpu_val) {
        CUDA_CHECK(cudaMemsetAsync(eng->d_has_cpu, 0, sizeof(int), stream));
        eng->d_has_cpu_val = 0;
    }
}

static void run_layer_pre_moe(
        inkling2_engine_t           *eng,
        int                          il,
        int                          ip,
        int                          n_blocks,
        int                          n_bank,
        const inkling2_loop_layer_t *loop,
        int                          exact,
        int                          copy_to_host) {
    const inkling2_model_t *m = eng->model;
    const int phys = inkling2_layer_phys(m, il);
    const inkling2_layer_t *L = &m->layers[phys];

    const bool  is_swa   = L->is_swa;
    const int   n_embd   = (int)m->embedding_length;
    const int   n_head   = (int)m->head_count;
    const int   n_kv     = (int)m->head_count_kv;
    const int   head_dim = (int)m->head_dim;
    const int   q_dim    = n_head * head_dim;
    const int   kv_dim   = n_kv * head_dim;
    const int   n_rel    = (int)m->relative_length;
    const int   n_conv   = (int)m->shortconv_l_cache;
    const int   n_extent = is_swa ? (int)m->sliding_window : (int)m->relative_extent;
    const int   n_past   = n_conv - 1;
    const int   k_used   = (int)m->expert_used_count;
    const float eps      = m->rms_eps;
    cudaStream_t stream  = eng->stream;

    float *conv_slot = eng->d_conv_state + (size_t)il * m->sconv_channels * n_past;
    float *k_conv_st = conv_slot;
    float *v_conv_st = conv_slot + (size_t)kv_dim * n_past;
    float *a_conv_st = conv_slot + (size_t)(2 * kv_dim) * n_past;

    const int fused_mix = fused_mix_enabled();

    const float *d_messages = NULL;
    if (loop) {
        if (fused_mix) {
            float *msg_out[4] = {
                eng->d_messages + (size_t)0 * n_embd,
                eng->d_messages + (size_t)1 * n_embd,
                eng->d_messages + (size_t)2 * n_embd,
                eng->d_messages + (size_t)3 * n_embd
            };
            run_mix_fused(eng, eng->d_bank, n_bank, eng->d_bank_out, NULL, NULL,
                          (const float *)loop->msg_query.dev, NULL, msg_out, NULL,
                          INKLING2_LOOP_CTRL_COUNT);
        } else {
            run_mix_blocks(eng, eng->d_bank, n_bank, eng->d_bank_out,
                           (const float *)loop->msg_query.dev, eng->d_messages, INKLING2_LOOP_CTRL_COUNT);
        }
        d_messages = eng->d_messages;
    }

    // Layer input residual stream (d_cur stays invariant through pre_moe & moe_ffn_exec)
    const float *d_layer_in = eng->d_cur;
    if (!fused_mix) {
        CUDA_CHECK(cudaMemcpyAsync(eng->d_inpSA, eng->d_cur, (size_t)n_embd * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        d_layer_in = eng->d_inpSA;
    }

    // Attention inputs
    const float *norm_in[3];
    int attn_xq8_ready = 0;
    if (fused_mix && L->attn_res_query.dev != NULL && !(d_messages && loop)) {
        const int n_q = is_swa ? 1 : 3;
        const float *nw[3];
        float       *no[3];
        if (is_swa) {
            nw[0] = (const float *)L->attn_norm.dev;
            no[0] = eng->d_inp[0];
        } else {
            nw[0] = (const float *)L->attn_q_inp_norm.dev;
            nw[1] = (const float *)L->attn_k_inp_norm.dev;
            nw[2] = (const float *)L->attn_v_inp_norm.dev;
            no[0] = eng->d_inp[0];
            no[1] = eng->d_inp[1];
            no[2] = eng->d_inp[2];
        }
        void *xq8_dst = exact ? NULL : eng->d_xq8;
        run_mix_fused(eng, eng->d_blocks, n_blocks, d_layer_in, NULL, NULL,
                      (const float *)L->attn_res_query.dev, nw, no, xq8_dst, n_q);
        if (is_swa) {
            norm_in[0] = norm_in[1] = norm_in[2] = eng->d_inp[0];
        } else {
            norm_in[0] = eng->d_inp[0];
            norm_in[1] = eng->d_inp[1];
            norm_in[2] = eng->d_inp[2];
        }
        attn_xq8_ready = !exact;
    } else {
        const float *raw_in[3] = { d_layer_in, d_layer_in, d_layer_in };
        if (L->attn_res_query.dev != NULL) {
            const int n_q = is_swa ? 1 : 3;
            if (fused_mix) {
                float *mix_out[3] = {
                    eng->d_mixed + 0 * n_embd,
                    eng->d_mixed + 1 * n_embd,
                    eng->d_mixed + 2 * n_embd
                };
                run_mix_fused(eng, eng->d_blocks, n_blocks, d_layer_in, NULL, NULL,
                              (const float *)L->attn_res_query.dev, NULL, mix_out, NULL, n_q);
            } else {
                run_mix_blocks(eng, eng->d_blocks, n_blocks, d_layer_in,
                               (const float *)L->attn_res_query.dev, eng->d_mixed, n_q);
            }
            if (is_swa) {
                raw_in[0] = raw_in[1] = raw_in[2] = eng->d_mixed;
            } else {
                raw_in[0] = eng->d_mixed + 0 * n_embd;
                raw_in[1] = eng->d_mixed + 1 * n_embd;
                raw_in[2] = eng->d_mixed + 2 * n_embd;
            }
        }

        if (d_messages && loop) {
            for (int j = 0; j < 3; ++j) {
                inkling2_loop_control_f32(
                    raw_in[j],
                    d_messages + (size_t)j * n_embd,
                    (const float *)loop->ctrl_down[j].dev,
                    (const float *)loop->ctrl_gain[j].dev,
                    (const float *)loop->ctrl_forget[j].dev,
                    eng->d_inp[j],
                    eng->d_ctrl_scratch,
                    n_embd,
                    (int)m->loop_gate_rank,
                    eps);
            }
            if (is_swa) {
                for (int j = 0; j < 3; ++j) {
                    inkling2_rmsnorm_f32(eng->d_inp[j], (const float *)L->attn_norm.dev,
                                         eng->d_inp[j], n_embd, 1, eps);
                    norm_in[j] = eng->d_inp[j];
                }
            } else {
                inkling2_rmsnorm_f32(eng->d_inp[0], (const float *)L->attn_q_inp_norm.dev, eng->d_inp[0], n_embd, 1, eps);
                inkling2_rmsnorm_f32(eng->d_inp[1], (const float *)L->attn_k_inp_norm.dev, eng->d_inp[1], n_embd, 1, eps);
                inkling2_rmsnorm_f32(eng->d_inp[2], (const float *)L->attn_v_inp_norm.dev, eng->d_inp[2], n_embd, 1, eps);
                norm_in[0] = eng->d_inp[0];
                norm_in[1] = eng->d_inp[1];
                norm_in[2] = eng->d_inp[2];
            }
        } else {
            if (is_swa) {
                inkling2_rmsnorm_f32(raw_in[0], (const float *)L->attn_norm.dev, eng->d_inp[0], n_embd, 1, eps);
                norm_in[0] = norm_in[1] = norm_in[2] = eng->d_inp[0];
            } else {
                inkling2_rmsnorm_f32(raw_in[0], (const float *)L->attn_q_inp_norm.dev, eng->d_inp[0], n_embd, 1, eps);
                inkling2_rmsnorm_f32(raw_in[1], (const float *)L->attn_k_inp_norm.dev, eng->d_inp[1], n_embd, 1, eps);
                inkling2_rmsnorm_f32(raw_in[2], (const float *)L->attn_v_inp_norm.dev, eng->d_inp[2], n_embd, 1, eps);
                norm_in[0] = eng->d_inp[0];
                norm_in[1] = eng->d_inp[1];
                norm_in[2] = eng->d_inp[2];
            }
        }
    }

    // Self-attention projections + shortconvs
    const float *k_dyn = NULL;
    const float *v_dyn = NULL;

    if (exact) {
        inkling2_mat_vec_q8_0_f32(L->wq.dev,        norm_in[0], eng->d_q,    n_embd, q_dim);
        inkling2_mat_vec_q8_0_f32(L->attn_rel.dev,  norm_in[0], eng->d_r,    n_embd, n_rel * n_head);
        inkling2_mat_vec_q8_0_f32(L->wqkv_gate.dev, norm_in[0], eng->d_gate, n_embd, q_dim);

        inkling2_mat_vec_q8_0_f32(L->wk.dev, norm_in[1], eng->d_k, n_embd, kv_dim);
        if (!is_swa) {
            inkling2_mat_vec_bf16_f32(L->attn_k_conv_proj.dev, norm_in[1], eng->d_k_dyn, n_embd, n_conv * n_kv);
            k_dyn = eng->d_k_dyn;
        }
        inkling2_shortconv_step_f32(eng->d_k, (const float *)L->attn_k_conv.dev, k_dyn,
                                    k_conv_st, eng->d_k, kv_dim, n_conv, n_kv);

        inkling2_mat_vec_q8_0_f32(L->wv.dev, norm_in[2], eng->d_v, n_embd, kv_dim);
        if (!is_swa) {
            inkling2_mat_vec_bf16_f32(L->attn_v_conv_proj.dev, norm_in[2], eng->d_v_dyn, n_embd, n_conv * n_kv);
            v_dyn = eng->d_v_dyn;
        }
        inkling2_shortconv_step_f32(eng->d_v, (const float *)L->attn_v_conv.dev, v_dyn,
                                    v_conv_st, eng->d_v, kv_dim, n_conv, n_kv);
    } else {
        if (!attn_xq8_ready) {
            inkling2_quantize_q8_1(norm_in[0], eng->d_xq8, n_embd);
        }
        inkling2_mat_vec_q8_0_q8_1(L->wq.dev,        eng->d_xq8, eng->d_q,    n_embd, q_dim);
        inkling2_mat_vec_q8_0_q8_1(L->attn_rel.dev,  eng->d_xq8, eng->d_r,    n_embd, n_rel * n_head);
        inkling2_mat_vec_q8_0_q8_1(L->wqkv_gate.dev, eng->d_xq8, eng->d_gate, n_embd, q_dim);

        if (norm_in[1] != norm_in[0]) {
            inkling2_quantize_q8_1(norm_in[1], eng->d_xq8, n_embd);
        }
        inkling2_mat_vec_q8_0_q8_1(L->wk.dev, eng->d_xq8, eng->d_k, n_embd, kv_dim);
        if (!is_swa) {
            inkling2_mat_vec_bf16_f32(L->attn_k_conv_proj.dev, norm_in[1], eng->d_k_dyn, n_embd, n_conv * n_kv);
            k_dyn = eng->d_k_dyn;
        }
        inkling2_shortconv_step_f32(eng->d_k, (const float *)L->attn_k_conv.dev, k_dyn,
                                    k_conv_st, eng->d_k, kv_dim, n_conv, n_kv);

        if (norm_in[2] != norm_in[1]) {
            inkling2_quantize_q8_1(norm_in[2], eng->d_xq8, n_embd);
        }
        inkling2_mat_vec_q8_0_q8_1(L->wv.dev, eng->d_xq8, eng->d_v, n_embd, kv_dim);
        if (!is_swa) {
            inkling2_mat_vec_bf16_f32(L->attn_v_conv_proj.dev, norm_in[2], eng->d_v_dyn, n_embd, n_conv * n_kv);
            v_dyn = eng->d_v_dyn;
        }
        inkling2_shortconv_step_f32(eng->d_v, (const float *)L->attn_v_conv.dev, v_dyn,
                                    v_conv_st, eng->d_v, kv_dim, n_conv, n_kv);
    }

    // Clip, norm V, and apply device-resident log-scale tau on global layers
    inkling2_l2_clip_heads_f32_dev(eng->d_q, (const float *)L->attn_q_clip.dev, eng->d_q,
                                    head_dim, n_head, m->qk_clip, eng->d_tau, is_swa ? 0 : 1);
    inkling2_l2_clip_heads_f32_dev(eng->d_k, NULL, eng->d_k,
                                    head_dim, n_kv, m->qk_clip, eng->d_tau, 0);
    inkling2_rmsnorm_f32(eng->d_v, NULL, eng->d_v, head_dim, n_kv, eps);
    inkling2_l2_clip_heads_f32_dev(eng->d_r, (const float *)L->attn_rel_clip.dev, eng->d_r,
                                    n_rel, n_head, m->relative_clip, eng->d_tau, is_swa ? 0 : 1);

    // Sinks
    inkling2_mat_vec_bf16_f32(L->attn_sink_proj.dev, norm_in[0], eng->d_sinks, n_embd, n_head);

    // Attention + KV store + output sigmoid gate (reads device-resident d_pos)
    inkling2_attn_f32_dev_kv(
        eng->d_q, eng->d_k, eng->d_v, eng->d_r,
        (const float *)L->attn_rel_bias.dev, eng->d_sinks, eng->d_gate,
        eng->d_k_slots[il], eng->d_v_slots[il],
        eng->d_k_scale_slots[il], eng->d_v_scale_slots[il],
        eng->kv_type,
        eng->d_attn_out,
        n_head, n_kv, head_dim, n_rel, n_extent, eng->kv_cap[il], is_swa ? 1 : 0, eng->d_pos);

    // Output projection + post-attention shortconv
    if (exact) {
        inkling2_mat_vec_q8_0_f32(L->wo.dev, eng->d_attn_out, eng->d_tmp, q_dim, n_embd);
    } else {
        inkling2_quantize_q8_1(eng->d_attn_out, eng->d_xq8, q_dim);
        inkling2_mat_vec_q8_0_q8_1(L->wo.dev, eng->d_xq8, eng->d_tmp, q_dim, n_embd);
    }
    inkling2_shortconv_step_f32(eng->d_tmp, (const float *)L->attn_post_conv.dev, NULL,
                                a_conv_st, eng->d_tmp, n_embd, n_conv, 1);

    // Block boundary: push layer input into blocks at ip % block_size == 0 (without residual add)
    int ffn_n_blocks = n_blocks;
    const int is_boundary = (ip % (int)m->attn_res_block_size == 0);
    int ffn_xq8_ready = 0;

    if (fused_mix) {
        const float *d_last_a = is_boundary ? eng->d_tmp : d_layer_in;
        const float *d_last_b = is_boundary ? NULL : eng->d_tmp;
        if (is_boundary) {
            CUDA_CHECK(cudaMemcpyAsync(eng->d_blocks + (size_t)n_blocks * n_embd, d_layer_in,
                                       (size_t)n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            ffn_n_blocks++;
        }
        if (!(d_messages && loop)) {
            const float *nw[1] = { (const float *)L->ffn_norm.dev };
            float       *no[1] = { eng->d_norm_x };
            void *xq8_dst = exact ? NULL : eng->d_xq8;
            run_mix_fused(eng, eng->d_blocks, ffn_n_blocks, d_last_a, d_last_b, eng->d_ffn_inp,
                          (const float *)L->ffn_res_query.dev, nw, no, xq8_dst, 1);
            ffn_xq8_ready = !exact;
        } else {
            float *mix_out[1] = { eng->d_mixed };
            run_mix_fused(eng, eng->d_blocks, ffn_n_blocks, d_last_a, d_last_b, eng->d_ffn_inp,
                          (const float *)L->ffn_res_query.dev, NULL, mix_out, NULL, 1);
            inkling2_loop_control_f32(
                eng->d_mixed,
                d_messages + (size_t)INKLING2_LOOP_CTRL_FFN * n_embd,
                (const float *)loop->ctrl_down[INKLING2_LOOP_CTRL_FFN].dev,
                (const float *)loop->ctrl_gain[INKLING2_LOOP_CTRL_FFN].dev,
                (const float *)loop->ctrl_forget[INKLING2_LOOP_CTRL_FFN].dev,
                eng->d_inp[0],
                eng->d_ctrl_scratch,
                n_embd,
                (int)m->loop_gate_rank,
                eps);
            inkling2_rmsnorm_f32(eng->d_inp[0], (const float *)L->ffn_norm.dev, eng->d_norm_x, n_embd, 1, eps);
        }
    } else {
        if (is_boundary) {
            CUDA_CHECK(cudaMemcpyAsync(eng->d_blocks + (size_t)n_blocks * n_embd, d_layer_in,
                                       (size_t)n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            ffn_n_blocks++;
            CUDA_CHECK(cudaMemcpyAsync(eng->d_ffn_inp, eng->d_tmp,
                                       (size_t)n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        } else {
            inkling2_add_vec_f32(d_layer_in, eng->d_tmp, eng->d_ffn_inp, n_embd);
        }

        // MoE FFN pre-norm & router
        run_mix_blocks(eng, eng->d_blocks, ffn_n_blocks, eng->d_ffn_inp,
                       (const float *)L->ffn_res_query.dev, eng->d_mixed, 1);
        const float *ffn_pre_norm = eng->d_mixed;
        if (d_messages && loop) {
            inkling2_loop_control_f32(
                eng->d_mixed,
                d_messages + (size_t)INKLING2_LOOP_CTRL_FFN * n_embd,
                (const float *)loop->ctrl_down[INKLING2_LOOP_CTRL_FFN].dev,
                (const float *)loop->ctrl_gain[INKLING2_LOOP_CTRL_FFN].dev,
                (const float *)loop->ctrl_forget[INKLING2_LOOP_CTRL_FFN].dev,
                eng->d_inp[0],
                eng->d_ctrl_scratch,
                n_embd,
                (int)m->loop_gate_rank,
                eps);
            ffn_pre_norm = eng->d_inp[0];
        }
        inkling2_rmsnorm_f32(ffn_pre_norm, (const float *)L->ffn_norm.dev, eng->d_norm_x, n_embd, 1, eps);
    }

    inkling2_router_top8_f32(
        eng->d_norm_x,
        (const float *)L->ffn_gate_inp.dev,
        (const float *)L->ffn_exp_probs_b.dev,
        eng->d_topk_ids,
        eng->d_topk_w,
        n_embd,
        (int)m->expert_count,
        k_used,
        m->expert_weights_scale);

    if (!exact && !ffn_xq8_ready) {
        inkling2_quantize_q8_1(eng->d_norm_x, eng->d_xq8, n_embd);
    }

    if (copy_to_host) {
        CUDA_CHECK(cudaMemcpyAsync(eng->h_topk_ids, eng->d_topk_ids, (size_t)k_used * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->h_topk_w,   eng->d_topk_w,   (size_t)k_used * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->h_norm_x,   eng->d_norm_x,   (size_t)n_embd * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
    }
}

static void run_layer_post_moe(inkling2_engine_t *eng, int il) {
    const inkling2_model_t *m = eng->model;
    const int phys = inkling2_layer_phys(m, il);
    const inkling2_layer_t *L = &m->layers[phys];

    const int n_embd   = (int)m->embedding_length;
    const int n_kv     = (int)m->head_count_kv;
    const int head_dim = (int)m->head_dim;
    const int kv_dim   = n_kv * head_dim;
    const int n_conv   = (int)m->shortconv_l_cache;
    const int n_past   = n_conv - 1;

    float *conv_slot = eng->d_conv_state + (size_t)il * m->sconv_channels * n_past;
    float *f_conv_st = conv_slot + (size_t)(2 * kv_dim + n_embd) * n_past;

    if (fused_epilogue_enabled()) {
        inkling2_moe_epilogue_f32(eng->d_moe_out, eng->d_cpu_out, eng->d_has_cpu, eng->d_ffn_inp,
                                  (const float *)L->ffn_post_conv.dev, f_conv_st, eng->d_cur,
                                  n_embd, n_conv);
    } else {
        inkling2_shortconv_step_f32(eng->d_moe_out, (const float *)L->ffn_post_conv.dev, NULL,
                                    f_conv_st, eng->d_moe_out, n_embd, n_conv, 1);
        inkling2_add_vec_f32(eng->d_ffn_inp, eng->d_moe_out, eng->d_cur, n_embd);
    }
}

static inline int dspark_tap_for_visit(int visit) {
    if (visit == 5)  return 0;
    if (visit == 23) return 1;
    if (visit == 41) return 2;
    return -1;
}

static int          g_inkling2_plato_capture = 0;
static float       *g_inkling2_plato_capture_dst = NULL;
static int          g_inkling2_plato_inject_slot = -1;
static const float *g_inkling2_plato_inject_src = NULL;

void inkling2_plato_set_capture(int active, float *dst_all_slots) {
    g_inkling2_plato_capture = active;
    g_inkling2_plato_capture_dst = dst_all_slots;
}

void inkling2_plato_set_inject(int slot_0idx, const float *src_vec) {
    g_inkling2_plato_inject_slot = slot_0idx;
    g_inkling2_plato_inject_src = src_vec;
}

void inkling2_engine_reset_context(inkling2_engine_t *eng) {
    if (!eng || !eng->model) return;
    if (eng->d_conv_state) {
        size_t conv_bytes = (size_t)eng->model->n_slots * eng->model->sconv_channels * (eng->model->shortconv_l_cache - 1) * sizeof(float);
        CUDA_CHECK(cudaMemset(eng->d_conv_state, 0, conv_bytes));
    }
    eng->last_batch_n = 0;
}

static void run_layer(
        inkling2_engine_t           *eng,
        int                          visit,
        int                          il,
        int                          ip,
        int                         *n_blocks,
        int                          n_bank,
        const inkling2_loop_layer_t *loop) {
    if (visit < 0 || visit >= INKLING2_MAX_SLOTS) {
        fprintf(stderr, "[INKLING2] ERROR: visit=%d out of range [0, %d)\n", visit, INKLING2_MAX_SLOTS);
        abort();
    }
    const inkling2_model_t *m = eng->model;
    const int phys = inkling2_layer_phys(m, il);
    const int is_boundary = (ip % (int)m->attn_res_block_size == 0);
    if (is_boundary && *n_blocks >= INKLING2_MAX_BLOCKS_HIST) {
        fprintf(stderr, "[INKLING2] ERROR: block history overflow (%d)\n", *n_blocks);
        abort();
    }
    const int next_n_blocks = *n_blocks + (is_boundary ? 1 : 0);
    cudaStream_t stream = eng->stream;

    // DSpark taps 0..2 capture d_cur BEFORE visits 5, 23, 41 (outside CUDA graphs).
    if (inkling2_dspark_active()) {
        const int tap_idx = dspark_tap_for_visit(visit);
        if (tap_idx >= 0) {
            inkling2_dspark_tap_single(tap_idx, eng->d_cur, stream);
        }
    }

    // 1. Pre-MoE trunk (CUDA-graphed per visit when enabled)
    const int exact = tuff_exact();
    if (eng->use_graphs) {
        if (!eng->pre_moe_captured[visit]) {
            cudaGraph_t graph = NULL;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run_layer_pre_moe(eng, il, ip, *n_blocks, n_bank, loop, exact, 1);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&eng->pre_moe_graphs[visit], graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            eng->pre_moe_captured[visit] = 1;
        }
        CUDA_CHECK(cudaGraphLaunch(eng->pre_moe_graphs[visit], stream));
    } else {
        run_layer_pre_moe(eng, il, ip, *n_blocks, n_bank, loop, exact, 1);
    }
    *n_blocks = next_n_blocks;

    // 2. Wait for router ids, weights, and norm_x on pinned host memory, then execute MoE
    CUDA_CHECK(cudaStreamSynchronize(stream));
    run_moe_ffn_exec(eng, phys);

    // 3. Post-MoE epilogue (CUDA-graphed per visit when enabled)
    if (eng->use_graphs) {
        if (!eng->post_moe_captured[visit]) {
            cudaGraph_t graph = NULL;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run_layer_post_moe(eng, il);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&eng->post_moe_graphs[visit], graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            eng->post_moe_captured[visit] = 1;
        }
        CUDA_CHECK(cudaGraphLaunch(eng->post_moe_graphs[visit], stream));
    } else {
        run_layer_post_moe(eng, il);
    }

    if (g_inkling2_plato_capture && g_inkling2_plato_capture_dst) {
        const size_t n_embd = (size_t)m->embedding_length;
        CUDA_CHECK(cudaMemcpyAsync(g_inkling2_plato_capture_dst + (size_t)visit * n_embd, eng->d_cur, n_embd * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    if (g_inkling2_plato_inject_slot == visit && g_inkling2_plato_inject_src) {
        const size_t n_embd = (size_t)m->embedding_length;
        CUDA_CHECK(cudaMemcpyAsync(eng->d_cur, g_inkling2_plato_inject_src, n_embd * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
}

static void dequant_q8_0_row_f32(const block_q8_0 *row, float *dst, int n_embd) {
    const int nblk = n_embd / QK8_0;
    for (int b = 0; b < nblk; ++b) {
        const float d = _cvtsh_ss(row[b].d);
        float *out = dst + (size_t)b * QK8_0;
        const int8_t *qs = row[b].qs;
        for (int j = 0; j < QK8_0; ++j) {
            out[j] = d * (float)qs[j];
        }
    }
}

// -----------------------------------------------------------------------------
// H73: Doorbell CPU worker, arm/disarm, & 48-visit single-token graph
// -----------------------------------------------------------------------------
static void db_eval_request(inkling2_engine_t *eng) {
    inkling2_doorbell_t *bell = eng->h_bell;
    const inkling2_model_t *m = eng->model;
    const int phys_layer = bell->phys_layer;
    const int ncols      = bell->ncols;
    const int k_used     = bell->k_used;
    const int exact_flag = bell->exact_flag;

    const inkling2_layer_t *L = &m->layers[phys_layer];
    const ggml_type_t exps_type = (ggml_type_t)L->ffn_gate_up_exps.info.type;
    const int n_embd  = (int)m->embedding_length;
    const int ffn_dim = (int)m->expert_ffn_length;
    const float *scale_gu_arr   = (const float *)L->ffn_gate_up_exps_scale.data;
    const float *scale_down_arr = (const float *)L->ffn_down_exps_scale.data;
    inkling2_expert_cache_t *ec = eng->expert_cache;

    if (ncols == 1 || exact_flag != 0) {
        for (int c = 0; c < ncols; ++c) {
            const void *miss_gu[INKLING2_DB_MAX_TOPK];
            const void *miss_dn[INKLING2_DB_MAX_TOPK];
            float       miss_s_gu[INKLING2_DB_MAX_TOPK];
            float       miss_s_dn[INKLING2_DB_MAX_TOPK];
            float       miss_w[INKLING2_DB_MAX_TOPK];
            int         n_miss = 0;

            for (int k = 0; k < k_used; ++k) {
                const int idx = c * k_used + k;
                if (bell->slot_ids[idx] >= 0) continue;
                const int eid = bell->topk_ids[idx];
                const void *h_gu = NULL, *h_dn = NULL;
                inkling2_expert_cache_host_ptrs(ec, phys_layer, eid, &h_gu, &h_dn);
                miss_gu[n_miss]   = h_gu;
                miss_dn[n_miss]   = h_dn;
                miss_s_gu[n_miss] = scale_gu_arr   ? scale_gu_arr[eid]   : 1.0f;
                miss_s_dn[n_miss] = scale_down_arr ? scale_down_arr[eid] : 1.0f;
                miss_w[n_miss]    = bell->topk_w[idx];
                n_miss++;
            }
            inkling2_cpu_expert_eval(
                eng->cpu_expert,
                exps_type,
                n_embd,
                ffn_dim,
                m->situ_beta,
                m->situ_linear_beta,
                eng->h_bell_x + (size_t)c * n_embd,
                n_miss,
                miss_gu,
                miss_dn,
                miss_s_gu,
                miss_s_dn,
                miss_w,
                eng->h_bell_out + (size_t)c * n_embd);
        }
    } else {
        int         uniq_miss_ids[INKLING2_DB_MAX_PAIRS];
        const void *miss_gu[INKLING2_DB_MAX_PAIRS];
        const void *miss_dn[INKLING2_DB_MAX_PAIRS];
        float       miss_s_gu[INKLING2_DB_MAX_PAIRS];
        float       miss_s_dn[INKLING2_DB_MAX_PAIRS];
        uint32_t    miss_col_mask[INKLING2_DB_MAX_PAIRS];
        float       miss_col_w_tmp[INKLING2_DB_MAX_BATCH][INKLING2_DB_MAX_PAIRS];
        float       miss_col_w[INKLING2_DB_MAX_BATCH * INKLING2_DB_MAX_PAIRS];
        int         n_uniq_miss = 0;
        memset(miss_col_w_tmp, 0, sizeof(miss_col_w_tmp));

        for (int c = 0; c < ncols; ++c) {
            for (int k = 0; k < k_used; ++k) {
                const int idx = c * k_used + k;
                if (bell->slot_ids[idx] >= 0) continue;
                const int eid = bell->topk_ids[idx];
                const float w = bell->topk_w[idx];

                int u = -1;
                for (int j = 0; j < n_uniq_miss; ++j) {
                    if (uniq_miss_ids[j] == eid) {
                        u = j;
                        break;
                    }
                }
                if (u < 0) {
                    u = n_uniq_miss++;
                    uniq_miss_ids[u] = eid;
                    const void *h_gu = NULL, *h_dn = NULL;
                    inkling2_expert_cache_host_ptrs(ec, phys_layer, eid, &h_gu, &h_dn);
                    miss_gu[u]       = h_gu;
                    miss_dn[u]       = h_dn;
                    miss_s_gu[u]     = scale_gu_arr   ? scale_gu_arr[eid]   : 1.0f;
                    miss_s_dn[u]     = scale_down_arr ? scale_down_arr[eid] : 1.0f;
                    miss_col_mask[u] = 0u;
                }
                miss_col_mask[u]     |= (1u << c);
                miss_col_w_tmp[c][u] += w;
            }
        }

        if (n_uniq_miss > 0) {
            for (int c = 0; c < ncols; ++c) {
                for (int u = 0; u < n_uniq_miss; ++u) {
                    miss_col_w[c * n_uniq_miss + u] = miss_col_w_tmp[c][u];
                }
            }
            inkling2_cpu_expert_eval_ncols(
                eng->cpu_expert,
                exps_type,
                n_embd,
                ffn_dim,
                m->situ_beta,
                m->situ_linear_beta,
                eng->h_bell_x,
                ncols,
                n_uniq_miss,
                miss_gu,
                miss_dn,
                miss_s_gu,
                miss_s_dn,
                miss_col_mask,
                miss_col_w,
                eng->h_bell_out);
        } else {
            memset(eng->h_bell_out, 0, (size_t)ncols * n_embd * sizeof(float));
        }
    }
}

static void* db_worker_fn(void *arg) {
    inkling2_engine_t *eng = (inkling2_engine_t *)arg;
    inkling2_doorbell_t *bell = eng->h_bell;
    uint32_t seen_seq = 0;

    for (;;) {
        uint32_t req = __atomic_load_n(&bell->ring, __ATOMIC_ACQUIRE);
        if (req != seen_seq) {
            db_eval_request(eng);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            __atomic_store_n(&bell->ack, req, __ATOMIC_RELEASE);
            seen_seq = req;
            continue;
        }

        if (__atomic_load_n(&eng->db_stop, __ATOMIC_ACQUIRE)) {
            break;
        }

        if (__atomic_load_n(&eng->db_armed, __ATOMIC_ACQUIRE)) {
            _mm_pause();
            continue;
        }

        pthread_mutex_lock(&eng->db_mu);
        while (!__atomic_load_n(&eng->db_stop, __ATOMIC_ACQUIRE) &&
               !__atomic_load_n(&eng->db_armed, __ATOMIC_ACQUIRE) &&
               __atomic_load_n(&bell->ring, __ATOMIC_ACQUIRE) == seen_seq) {
            pthread_cond_wait(&eng->db_cv, &eng->db_mu);
        }
        pthread_mutex_unlock(&eng->db_mu);
    }
    return NULL;
}

static void db_arm(inkling2_engine_t *eng) {
    pthread_mutex_lock(&eng->db_mu);
    __atomic_store_n(&eng->db_armed, 1, __ATOMIC_RELEASE);
    pthread_cond_signal(&eng->db_cv);
    pthread_mutex_unlock(&eng->db_mu);
}

static void db_disarm(inkling2_engine_t *eng) {
    pthread_mutex_lock(&eng->db_mu);
    __atomic_store_n(&eng->db_armed, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&eng->db_mu);
}

static int db_check_abort(inkling2_engine_t *eng) {
    if (!eng->h_bell) return 0;
    if (__atomic_load_n(&eng->h_bell->abort, __ATOMIC_ACQUIRE) != 0u) {
        fprintf(stderr, "[INKLING2] ERROR: doorbell watchdog/abort triggered\n");
        return -1;
    }
    return 0;
}

static int compute_final_n_blocks(const inkling2_model_t *m) {
    int n_blocks = 0;
    const int start  = (int)m->loop_start;
    const int end    = (int)m->loop_end;
    const int n_phys = (int)m->block_count;
    const int bsz    = (int)m->attn_res_block_size;
    for (int il = 0; il < start; ++il) {
        if (il % bsz == 0) n_blocks++;
    }
    const int prelude_n_blocks = n_blocks;
    for (uint32_t pass = 0; pass < m->loop_count; ++pass) {
        if (pass > 0) n_blocks = prelude_n_blocks;
        for (int ip = start; ip < end; ++ip) {
            if (ip % bsz == 0) n_blocks++;
        }
    }
    for (int il = end; il < n_phys; ++il) {
        if (il % bsz == 0) n_blocks++;
    }
    return n_blocks;
}

static void run_single_layer_doorbell(
        inkling2_engine_t           *eng,
        int                          visit,
        int                          il,
        int                          ip,
        int                         *n_blocks,
        int                          n_bank,
        const inkling2_loop_layer_t *loop,
        int                          exact,
        int                          dspark_on) {
    const inkling2_model_t *m = eng->model;
    const int phys = inkling2_layer_phys(m, il);
    const inkling2_layer_t *L = &m->layers[phys];
    const int is_boundary = (ip % (int)m->attn_res_block_size == 0);
    if (is_boundary && *n_blocks >= INKLING2_MAX_BLOCKS_HIST) {
        fprintf(stderr, "[INKLING2] ERROR: block history overflow (%d)\n", *n_blocks);
        abort();
    }
    const int next_n_blocks = *n_blocks + (is_boundary ? 1 : 0);
    cudaStream_t stream = eng->stream;

    if (dspark_on) {
        const int tap_idx = dspark_tap_for_visit(visit);
        if (tap_idx >= 0) {
            inkling2_dspark_tap_single(tap_idx, eng->d_cur, stream);
        }
    }

    run_layer_pre_moe(eng, il, ip, *n_blocks, n_bank, loop, exact, 0);
    *n_blocks = next_n_blocks;

    inkling2_doorbell_moe_step(
        visit,
        phys,
        (int)L->ffn_gate_up_exps.info.type,
        (int)m->expert_count,
        (int)m->expert_used_count,
        1,
        exact,
        (int)m->embedding_length,
        (int)m->expert_ffn_length,
        m->situ_beta,
        m->situ_linear_beta,
        eng->d_layer_pools,
        eng->d_slot_of,
        eng->d_topk_ids,
        eng->d_topk_w,
        eng->d_norm_x,
        exact ? NULL : eng->d_xq8,
        eng->d_moe_act,
        eng->d_moe_act_q8,
        eng->d_moe_out,
        eng->d_bell,
        eng->d_bell_x,
        eng->d_bell_out,
        eng->d_seq_dev,
        eng->d_db_plan,
        eng->db_watchdog_ns);

    run_layer_post_moe(eng, il);
}

static void run_single_48_visits_doorbell(inkling2_engine_t *eng, int exact, int dspark_on) {
    const inkling2_model_t *m = eng->model;
    const int n_embd = (int)m->embedding_length;
    const int start  = (int)m->loop_start;
    const int end    = (int)m->loop_end;
    const int n_phys = (int)m->block_count;
    cudaStream_t stream = eng->stream;

    int n_blocks = 0;
    int visit    = 0;

    for (int il = 0; il < start; ++il) {
        run_single_layer_doorbell(eng, visit++, il, il, &n_blocks, 0, NULL, exact, dspark_on);
    }

    CUDA_CHECK(cudaMemcpyAsync(eng->d_prelude, eng->d_cur, (size_t)n_embd * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    const int prelude_n_blocks = n_blocks;

    int n_bank = 0;
    for (uint32_t pass = 0; pass < m->loop_count; ++pass) {
        if (pass > 0) {
            const int bank_start = prelude_n_blocks + 1;
            n_bank = n_blocks - bank_start;
            if (n_bank < 0) n_bank = 0;
            if (n_bank > 0) {
                CUDA_CHECK(cudaMemcpyAsync(eng->d_bank, eng->d_blocks + (size_t)bank_start * n_embd,
                                           (size_t)n_bank * n_embd * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(eng->d_bank_out, eng->d_cur, (size_t)n_embd * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_cur, eng->d_prelude, (size_t)n_embd * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            n_blocks = prelude_n_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = (pass == 0) ? ip : (n_phys + (int)(pass - 1) * (end - start) + (ip - start));
            const inkling2_loop_layer_t *loop = (pass == 0) ? NULL : &m->loop_layers[ip - start];
            run_single_layer_doorbell(eng, visit++, il, ip, &n_blocks, n_bank, loop, exact, dspark_on);
        }
    }

    for (int il = end; il < n_phys; ++il) {
        run_single_layer_doorbell(eng, visit++, il, il, &n_blocks, 0, NULL, exact, dspark_on);
    }
}

static int32_t forward_token_internal(
        inkling2_engine_t *eng,
        int32_t            token,
        int                pos,
        int                need_head,
        int                allow_capture,
        float             *logits_out_row) {
    if (!eng || !eng->model) return -1;
    const inkling2_model_t *m = eng->model;
    if (pos < 0 || pos >= eng->max_context_len) {
        fprintf(stderr, "[INKLING2] ERROR: pos=%d outside [0, %d)\n", pos, eng->max_context_len);
        return -1;
    }
    if (inkling2_kv_ensure(eng, pos) != 0) return -1;
    if (token < 0 || (uint32_t)token >= m->vocab_size) {
        fprintf(stderr, "[INKLING2] ERROR: token=%d outside [0, %u)\n", token, m->vocab_size);
        return -1;
    }

    eng->last_batch_n = 0; // single-token step invalidates batch conv rollback snapshots

    const int dspark_on = inkling2_dspark_active();
    if (pos == 0 && dspark_on) {
        inkling2_dspark_reset();
    }

    cudaStream_t stream = eng->stream;
    inkling2_gpu_set_stream(stream);

    const int   n_embd = (int)m->embedding_length;
    const float eps    = m->rms_eps;
    const float tau    = 1.0f + m->log_scale_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / (float)m->log_scale_floor));

    // Update device-resident scalar parameters once per token (keeps layer graphs invariant)
    *eng->h_pos = pos;
    *eng->h_tau = tau;
    CUDA_CHECK(cudaMemcpyAsync(eng->d_pos, eng->h_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_tau, eng->h_tau, sizeof(float), cudaMemcpyHostToDevice, stream));

    // 1. Token embedding (GPU if uploaded, otherwise host-side Q8_0 dequant + H2D) + norm
    if (m->tok_embd.dev != NULL) {
        inkling2_embed_q8_0_f32(m->tok_embd.dev, token, eng->d_cur, n_embd);
    } else {
        const block_q8_0 *emb_row = (const block_q8_0 *)m->tok_embd.data + (size_t)token * (n_embd / QK8_0);
        dequant_q8_0_row_f32(emb_row, eng->h_embd, n_embd);
        CUDA_CHECK(cudaMemcpyAsync(eng->d_cur, eng->h_embd, (size_t)n_embd * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
    }
    inkling2_rmsnorm_f32(eng->d_cur, (const float *)m->tok_norm.dev, eng->d_cur, n_embd, 1, eps);

    int n_blocks = 0;
    int visit    = 0;
    const int start  = (int)m->loop_start;
    const int end    = (int)m->loop_end;
    const int n_phys = (int)m->block_count;
    const int exact  = tuff_exact();

    if (eng->use_doorbell) {
        if (db_check_abort(eng) != 0) return -1;
        inkling2_expert_cache_sync_snapshot(eng->expert_cache, eng->d_slot_of, stream);
        db_arm(eng);
        if (!eng->doorbell_captured[exact]) {
            cudaGraph_t graph = NULL;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run_single_48_visits_doorbell(eng, exact, dspark_on);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&eng->doorbell_graphs[exact], graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            eng->doorbell_captured[exact] = 1;
        }
        CUDA_CHECK(cudaGraphLaunch(eng->doorbell_graphs[exact], stream));
        n_blocks = compute_final_n_blocks(m);
        visit    = (int)m->n_slots;
    } else {
        // 2. Prelude: physical layers 0 .. loop_start - 1 (visits 0..5)
        for (int il = 0; il < start; ++il) {
            run_layer(eng, visit++, il, il, &n_blocks, 0, NULL);
        }

        // Save prelude state & block count
        CUDA_CHECK(cudaMemcpyAsync(eng->d_prelude, eng->d_cur, (size_t)n_embd * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        const int prelude_n_blocks = n_blocks;

        // 3. Looped core passes (visits 6..17, 18..29, 30..41)
        int n_bank = 0;
        for (uint32_t pass = 0; pass < m->loop_count; ++pass) {
            if (pass > 0) {
                // bank = blocks[prelude_n_blocks + 1 .. n_blocks - 1], bank_out = cur
                const int bank_start = prelude_n_blocks + 1;
                n_bank = n_blocks - bank_start;
                if (n_bank < 0) n_bank = 0;
                if (n_bank > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(eng->d_bank, eng->d_blocks + (size_t)bank_start * n_embd,
                                               (size_t)n_bank * n_embd * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream));
                }
                CUDA_CHECK(cudaMemcpyAsync(eng->d_bank_out, eng->d_cur, (size_t)n_embd * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(eng->d_cur, eng->d_prelude, (size_t)n_embd * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                n_blocks = prelude_n_blocks;
            }

            for (int ip = start; ip < end; ++ip) {
                const int il = (pass == 0) ? ip : (n_phys + (int)(pass - 1) * (end - start) + (ip - start));
                const inkling2_loop_layer_t *loop = (pass == 0) ? NULL : &m->loop_layers[ip - start];
                run_layer(eng, visit++, il, ip, &n_blocks, n_bank, loop);
            }
        }

        // 4. Postlude: physical layers loop_end .. n_phys - 1 (visits 42..47)
        for (int il = end; il < n_phys; ++il) {
            run_layer(eng, visit++, il, il, &n_blocks, 0, NULL);
        }
    }

    // 5. Output norm + DSpark tap 3 (needed even if need_head == 0 when DSpark is active)
    int out_xq8_ready = 0;
    if (need_head || dspark_on) {
        if (fused_mix_enabled()) {
            const float *nw[1] = { (const float *)m->output_norm.dev };
            float       *no[1] = { eng->d_norm_x };
            void *xq8_dst = (need_head && !tuff_exact()) ? eng->d_xq8 : NULL;
            run_mix_fused(eng, eng->d_blocks, n_blocks, eng->d_cur, NULL, NULL,
                          (const float *)m->output_res_query.dev, nw, no, xq8_dst, 1);
            out_xq8_ready = (xq8_dst != NULL);
        } else {
            run_mix_blocks(eng, eng->d_blocks, n_blocks, eng->d_cur,
                           (const float *)m->output_res_query.dev, eng->d_mixed, 1);
            inkling2_rmsnorm_f32(eng->d_mixed, (const float *)m->output_norm.dev, eng->d_norm_x, n_embd, 1, eps);
        }
        if (dspark_on) {
            inkling2_dspark_tap_single(3, eng->d_norm_x, stream);
            inkling2_dspark_commit_single(pos, stream);
        }
    }

    int32_t best_token = 0;
    int stream_synced = 0;
    if (need_head) {
        // Output projection + softcap + argmax
        if (exact) {
            inkling2_mat_vec_q8_0_f32(m->output.dev, eng->d_norm_x, eng->d_logits, n_embd, (int)m->vocab_size_unpadded);
        } else {
            if (!out_xq8_ready) {
                inkling2_quantize_q8_1(eng->d_norm_x, eng->d_xq8, n_embd);
            }
            inkling2_mat_vec_q8_0_q8_1(m->output.dev, eng->d_xq8, eng->d_logits, n_embd, (int)m->vocab_size_unpadded);
        }
        inkling2_logit_softcap_argmax_f32(eng->d_logits, eng->d_block_max, eng->d_block_idx, eng->d_best_token,
                                          (int)m->vocab_size_unpadded, m->final_logit_softcapping);

        const bool capture = allow_capture && tuff_logit_capture_is_enabled && tuff_logit_capture_is_enabled();

        if (logits_out_row != NULL) {
            CUDA_CHECK(cudaMemcpyAsync(eng->h_best, eng->d_best_token, sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->h_logits, eng->d_logits,
                                       (size_t)m->vocab_size_unpadded * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            stream_synced = 1;
            memcpy(logits_out_row, eng->h_logits, (size_t)m->vocab_size_unpadded * sizeof(float));
            best_token = *eng->h_best;
            sampler_accept_token(&eng->sampler, best_token);
        } else if (eng->sampler_params.temp > 0.0f) {
            CUDA_CHECK(cudaMemcpyAsync(eng->h_logits, eng->d_logits,
                                       (size_t)m->vocab_size_unpadded * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            stream_synced = 1;
            if (capture && tuff_logit_capture) {
                tuff_logit_capture(eng->h_logits, m->vocab_size_unpadded);
            }
            best_token = sampler_sample(&eng->sampler, eng->h_logits, (int32_t)m->vocab_size_unpadded);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(eng->h_best, eng->d_best_token, sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
            if (capture) {
                CUDA_CHECK(cudaMemcpyAsync(eng->h_logits, eng->d_logits,
                                           (size_t)m->vocab_size_unpadded * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            stream_synced = 1;
            if (capture && tuff_logit_capture) {
                tuff_logit_capture(eng->h_logits, m->vocab_size_unpadded);
            }
            best_token = *eng->h_best;
            sampler_accept_token(&eng->sampler, best_token);
        }
    }

    const int plato_active = (g_inkling2_plato_capture || g_inkling2_plato_inject_slot >= 0);
    if (eng->use_doorbell && !plato_active) {
        if (!stream_synced) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        db_disarm(eng);
        if (db_check_abort(eng) != 0) {
            return -1;
        }
        inkling2_expert_cache_post_forward_visits(
            eng->expert_cache, eng->h_bell->visit_log, visit, eng->cpu_admit);
    }

    inkling2_expert_cache_step(eng->expert_cache);
    return best_token;
}

int32_t inkling2_engine_forward_token(inkling2_engine_t *eng, int32_t token, int pos) {
    return forward_token_internal(eng, token, pos, 1, 1, NULL);
}

// -----------------------------------------------------------------------------
// Lockstep ncols batched forward + causal shortconv rollback
// -----------------------------------------------------------------------------
static void run_mix_blocks_ncols(
        inkling2_engine_t *eng,
        const float       *d_base_blocks,
        int                n_blocks,
        const float       *d_cur,
        const float       *d_query,
        float             *d_out,
        int                n_queries,
        int                ncols) {
    const int n_embd = (int)eng->model->embedding_length;
    const float *ptrs[INKLING2_MAX_BLOCKS_HIST + 1];
    for (int i = 0; i < n_blocks; ++i) {
        ptrs[i] = d_base_blocks + (size_t)i * ncols * n_embd;
    }
    ptrs[n_blocks] = d_cur;
    inkling2_mix_blocks_f32_ncols(ptrs, n_blocks + 1, d_query, d_out, eng->d_b_mix_scratch,
                                  n_embd, n_queries, eng->model->rms_eps, ncols);
}

static void run_mix_fused_ncols(
        inkling2_engine_t  *eng,
        const float        *d_base_blocks,
        int                 n_blocks,
        const float        *d_last_a,
        const float        *d_last_b,
        float              *d_last_out,
        const float        *d_query,
        const float *const *h_norm_w,
        float *const       *h_norm_out,
        void               *d_xq8,
        int                 n_queries,
        int                 ncols) {
    const int n_embd = (int)eng->model->embedding_length;
    const float *ptrs[INKLING2_MAX_BLOCKS_HIST + 1];
    for (int i = 0; i < n_blocks; ++i) {
        ptrs[i] = d_base_blocks + (size_t)i * ncols * n_embd;
    }
    ptrs[n_blocks] = d_last_a;
    inkling2_mix_rmsnorm_q8_1_f32_ncols(
        ptrs, n_blocks + 1, d_last_b ? d_last_a : NULL, d_last_b, d_last_out,
        d_query, h_norm_w, h_norm_out, d_xq8, n_embd, n_queries, eng->model->rms_eps, ncols);
}

static void run_batch_moe_ffn_exec(inkling2_engine_t *eng, int phys_layer, int ncols, int exact) {
    const inkling2_model_t *m = eng->model;
    const inkling2_layer_t *L = &m->layers[phys_layer];
    const int n_embd  = (int)m->embedding_length;
    const int ffn_dim = (int)m->expert_ffn_length;
    const int k_used  = (int)m->expert_used_count;
    cudaStream_t stream = eng->stream;

    inkling2_expert_cache_t *ec = eng->expert_cache;
    int b_slots[INKLING2_MAX_BATCH * 8];
    inkling2_expert_cache_lookup_cpu(ec, phys_layer, eng->h_b_topk_ids, ncols * k_used, b_slots, stream);

    const float *scale_gu_arr   = (const float *)L->ffn_gate_up_exps_scale.data;
    const float *scale_down_arr = (const float *)L->ffn_down_exps_scale.data;

    // 1. Deduplicate hit and miss experts across all columns in the batch
    tuff_moe_plan_t plan;
    tuff_moe_plan_ncols(ncols, k_used, eng->h_b_topk_ids, eng->h_b_topk_w, b_slots, &plan);

    const int   n_unique_hits = plan.n_hits;
    const void *hit_gu[TUFF_MOE_MAX_UNIQUE], *hit_dn[TUFF_MOE_MAX_UNIQUE];
    float       hit_s_gu[TUFF_MOE_MAX_UNIQUE], hit_s_dn[TUFF_MOE_MAX_UNIQUE];
    uint32_t    h_col_mask[TUFF_MOE_MAX_UNIQUE];
    float       h_col_w[INKLING2_MAX_BATCH * TUFF_MOE_MAX_UNIQUE];

    for (int u = 0; u < n_unique_hits; ++u) {
        const int eid  = plan.hits[u].expert_id;
        const int slot = plan.hits[u].slot;
        void *d_gu = NULL, *d_dn = NULL;
        inkling2_expert_cache_slot_ptrs(ec, phys_layer, slot, &d_gu, &d_dn);
        hit_gu[u]     = d_gu;
        hit_dn[u]     = d_dn;
        hit_s_gu[u]   = scale_gu_arr   ? scale_gu_arr[eid]   : 1.0f;
        hit_s_dn[u]   = scale_down_arr ? scale_down_arr[eid] : 1.0f;
        h_col_mask[u] = plan.hits[u].col_mask;
    }

    for (int c = 0; c < ncols; ++c) {
        for (int u = 0; u < n_unique_hits; ++u) {
            h_col_w[c * n_unique_hits + u] = plan.hits[u].col_w[c];
        }
    }

    // 2. Launch GPU hit experts asynchronously on `stream`
    const ggml_type_t exps_type = (ggml_type_t)L->ffn_gate_up_exps.info.type;
    inkling2_hit_experts_eval_q8_1_ncols(
        (int)exps_type,
        eng->d_b_norm_x,
        exact ? NULL : eng->d_b_xq8,
        n_unique_hits,
        hit_gu,
        hit_dn,
        hit_s_gu,
        hit_s_dn,
        h_col_mask,
        h_col_w,
        eng->d_b_moe_act,
        eng->d_b_moe_act_q8,
        eng->d_b_moe_out,
        n_embd,
        ffn_dim,
        m->situ_beta,
        m->situ_linear_beta,
        ncols);

    // 3. Evaluate deduplicated missed experts once on CPU, and collect IDs for admission
    const int   n_uniq_miss = plan.n_misses;
    int         uniq_miss_ids[TUFF_MOE_MAX_UNIQUE];
    const void *miss_gu[TUFF_MOE_MAX_UNIQUE], *miss_dn[TUFF_MOE_MAX_UNIQUE];
    float       miss_s_gu[TUFF_MOE_MAX_UNIQUE], miss_s_dn[TUFF_MOE_MAX_UNIQUE];
    uint32_t    miss_col_mask[TUFF_MOE_MAX_UNIQUE];
    float       miss_col_w[INKLING2_MAX_BATCH * TUFF_MOE_MAX_UNIQUE];

    if (n_uniq_miss > 0) {
        for (int u = 0; u < n_uniq_miss; ++u) {
            const int eid = plan.misses[u].expert_id;
            uniq_miss_ids[u] = eid;
            const void *h_gu = NULL, *h_dn = NULL;
            inkling2_expert_cache_host_ptrs(ec, phys_layer, eid, &h_gu, &h_dn);
            miss_gu[u]       = h_gu;
            miss_dn[u]       = h_dn;
            miss_s_gu[u]     = scale_gu_arr   ? scale_gu_arr[eid]   : 1.0f;
            miss_s_dn[u]     = scale_down_arr ? scale_down_arr[eid] : 1.0f;
            miss_col_mask[u] = plan.misses[u].col_mask;
        }
        for (int c = 0; c < ncols; ++c) {
            for (int u = 0; u < n_uniq_miss; ++u) {
                miss_col_w[c * n_uniq_miss + u] = plan.misses[u].col_w[c];
            }
        }
        inkling2_cpu_expert_eval_ncols(
            eng->cpu_expert,
            exps_type,
            n_embd,
            ffn_dim,
            m->situ_beta,
            m->situ_linear_beta,
            eng->h_b_norm_x,
            ncols,
            n_uniq_miss,
            miss_gu,
            miss_dn,
            miss_s_gu,
            miss_s_dn,
            miss_col_mask,
            miss_col_w,
            eng->h_b_cpu_out);
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_cpu_out, eng->h_b_cpu_out,
                                   (size_t)ncols * n_embd * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        if (fused_epilogue_enabled()) {
            if (!eng->d_b_has_cpu_val) {
                CUDA_CHECK(cudaMemcpyAsync(eng->d_b_has_cpu, eng->h_one, sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
                eng->d_b_has_cpu_val = 1;
            }
        } else {
            inkling2_add_vec_f32(eng->d_b_moe_out, eng->d_b_cpu_out, eng->d_b_moe_out, ncols * n_embd);
        }
    } else if (fused_epilogue_enabled() && eng->d_b_has_cpu_val) {
        CUDA_CHECK(cudaMemsetAsync(eng->d_b_has_cpu, 0, sizeof(int), stream));
        eng->d_b_has_cpu_val = 0;
    }

    // 4. Admit unique missed experts asynchronously on copy_stream
    if (n_uniq_miss > 0) {
        inkling2_expert_cache_admit(ec, phys_layer, uniq_miss_ids, n_uniq_miss, eng->cpu_admit);
    }
}

static void run_batch_layer_pre_moe(
        inkling2_engine_t           *eng,
        int                          il,
        int                          ip,
        int                          n_blocks,
        int                          n_bank,
        const inkling2_loop_layer_t *loop,
        int                          ncols,
        int                          exact,
        int                          copy_to_host) {
    const inkling2_model_t *m = eng->model;
    const int phys = inkling2_layer_phys(m, il);
    const inkling2_layer_t *L = &m->layers[phys];

    const bool  is_swa   = L->is_swa;
    const int   n_embd   = (int)m->embedding_length;
    const int   n_head   = (int)m->head_count;
    const int   n_kv     = (int)m->head_count_kv;
    const int   head_dim = (int)m->head_dim;
    const int   q_dim    = n_head * head_dim;
    const int   kv_dim   = n_kv * head_dim;
    const int   n_rel    = (int)m->relative_length;
    const int   n_conv   = (int)m->shortconv_l_cache;
    const int   n_extent = is_swa ? (int)m->sliding_window : (int)m->relative_extent;
    const int   n_past   = n_conv - 1;
    const int   k_used   = (int)m->expert_used_count;
    const float eps      = m->rms_eps;
    cudaStream_t stream  = eng->stream;

    const size_t slot_floats = (size_t)m->sconv_channels * n_past;
    const size_t conv_floats = (size_t)m->n_slots * slot_floats;
    float *conv_slot  = eng->d_conv_state + (size_t)il * slot_floats;
    float *snap_slot0 = eng->d_conv_snap  + (size_t)il * slot_floats;
    float *k_conv_st  = conv_slot;
    float *v_conv_st  = conv_slot  + (size_t)kv_dim * n_past;
    float *a_conv_st  = conv_slot  + (size_t)(2 * kv_dim) * n_past;
    float *k_snap_st  = snap_slot0;
    float *v_snap_st  = snap_slot0 + (size_t)kv_dim * n_past;
    float *a_snap_st  = snap_slot0 + (size_t)(2 * kv_dim) * n_past;

    const int fused_mix = fused_mix_enabled();

    const float *d_messages = NULL;
    if (loop) {
        if (fused_mix) {
            float *msg_out[4] = {
                eng->d_b_messages + (size_t)0 * ncols * n_embd,
                eng->d_b_messages + (size_t)1 * ncols * n_embd,
                eng->d_b_messages + (size_t)2 * ncols * n_embd,
                eng->d_b_messages + (size_t)3 * ncols * n_embd
            };
            run_mix_fused_ncols(eng, eng->d_b_bank, n_bank, eng->d_b_bank_out, NULL, NULL,
                                (const float *)loop->msg_query.dev, NULL, msg_out, NULL,
                                INKLING2_LOOP_CTRL_COUNT, ncols);
        } else {
            run_mix_blocks_ncols(eng, eng->d_b_bank, n_bank, eng->d_b_bank_out,
                                 (const float *)loop->msg_query.dev, eng->d_b_messages,
                                 INKLING2_LOOP_CTRL_COUNT, ncols);
        }
        d_messages = eng->d_b_messages;
    }

    // Layer input residual stream (d_b_cur stays invariant through pre_moe & moe_ffn_exec)
    const float *d_layer_in = eng->d_b_cur;
    if (!fused_mix) {
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_inpSA, eng->d_b_cur, (size_t)ncols * n_embd * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        d_layer_in = eng->d_b_inpSA;
    }

    // Attention inputs
    const float *norm_in[3];
    int attn_xq8_ready = 0;
    if (fused_mix && L->attn_res_query.dev != NULL && !(d_messages && loop)) {
        const int n_q = is_swa ? 1 : 3;
        const float *nw[3];
        float       *no[3];
        if (is_swa) {
            nw[0] = (const float *)L->attn_norm.dev;
            no[0] = eng->d_b_inp[0];
        } else {
            nw[0] = (const float *)L->attn_q_inp_norm.dev;
            nw[1] = (const float *)L->attn_k_inp_norm.dev;
            nw[2] = (const float *)L->attn_v_inp_norm.dev;
            no[0] = eng->d_b_inp[0];
            no[1] = eng->d_b_inp[1];
            no[2] = eng->d_b_inp[2];
        }
        void *xq8_dst = exact ? NULL : eng->d_b_xq8;
        run_mix_fused_ncols(eng, eng->d_b_blocks, n_blocks, d_layer_in, NULL, NULL,
                            (const float *)L->attn_res_query.dev, nw, no, xq8_dst, n_q, ncols);
        if (is_swa) {
            norm_in[0] = norm_in[1] = norm_in[2] = eng->d_b_inp[0];
        } else {
            norm_in[0] = eng->d_b_inp[0];
            norm_in[1] = eng->d_b_inp[1];
            norm_in[2] = eng->d_b_inp[2];
        }
        attn_xq8_ready = !exact;
    } else {
        const float *raw_in[3] = { d_layer_in, d_layer_in, d_layer_in };
        if (L->attn_res_query.dev != NULL) {
            const int n_q = is_swa ? 1 : 3;
            if (fused_mix) {
                float *mix_out[3] = {
                    eng->d_b_mixed + (size_t)0 * ncols * n_embd,
                    eng->d_b_mixed + (size_t)1 * ncols * n_embd,
                    eng->d_b_mixed + (size_t)2 * ncols * n_embd
                };
                run_mix_fused_ncols(eng, eng->d_b_blocks, n_blocks, d_layer_in, NULL, NULL,
                                    (const float *)L->attn_res_query.dev, NULL, mix_out, NULL, n_q, ncols);
            } else {
                run_mix_blocks_ncols(eng, eng->d_b_blocks, n_blocks, d_layer_in,
                                     (const float *)L->attn_res_query.dev, eng->d_b_mixed, n_q, ncols);
            }
            if (is_swa) {
                raw_in[0] = raw_in[1] = raw_in[2] = eng->d_b_mixed;
            } else {
                raw_in[0] = eng->d_b_mixed + (size_t)0 * ncols * n_embd;
                raw_in[1] = eng->d_b_mixed + (size_t)1 * ncols * n_embd;
                raw_in[2] = eng->d_b_mixed + (size_t)2 * ncols * n_embd;
            }
        }

        if (d_messages && loop) {
            for (int j = 0; j < 3; ++j) {
                inkling2_loop_control_f32_ncols(
                    raw_in[j],
                    d_messages + (size_t)j * ncols * n_embd,
                    (const float *)loop->ctrl_down[j].dev,
                    (const float *)loop->ctrl_gain[j].dev,
                    (const float *)loop->ctrl_forget[j].dev,
                    eng->d_b_inp[j],
                    eng->d_b_ctrl_scratch,
                    n_embd,
                    (int)m->loop_gate_rank,
                    eps,
                    ncols);
            }
            if (is_swa) {
                for (int j = 0; j < 3; ++j) {
                    inkling2_rmsnorm_f32(eng->d_b_inp[j], (const float *)L->attn_norm.dev,
                                         eng->d_b_inp[j], n_embd, ncols, eps);
                    norm_in[j] = eng->d_b_inp[j];
                }
            } else {
                inkling2_rmsnorm_f32(eng->d_b_inp[0], (const float *)L->attn_q_inp_norm.dev, eng->d_b_inp[0], n_embd, ncols, eps);
                inkling2_rmsnorm_f32(eng->d_b_inp[1], (const float *)L->attn_k_inp_norm.dev, eng->d_b_inp[1], n_embd, ncols, eps);
                inkling2_rmsnorm_f32(eng->d_b_inp[2], (const float *)L->attn_v_inp_norm.dev, eng->d_b_inp[2], n_embd, ncols, eps);
                norm_in[0] = eng->d_b_inp[0];
                norm_in[1] = eng->d_b_inp[1];
                norm_in[2] = eng->d_b_inp[2];
            }
        } else {
            if (is_swa) {
                inkling2_rmsnorm_f32(raw_in[0], (const float *)L->attn_norm.dev, eng->d_b_inp[0], n_embd, ncols, eps);
                norm_in[0] = norm_in[1] = norm_in[2] = eng->d_b_inp[0];
            } else {
                inkling2_rmsnorm_f32(raw_in[0], (const float *)L->attn_q_inp_norm.dev, eng->d_b_inp[0], n_embd, ncols, eps);
                inkling2_rmsnorm_f32(raw_in[1], (const float *)L->attn_k_inp_norm.dev, eng->d_b_inp[1], n_embd, ncols, eps);
                inkling2_rmsnorm_f32(raw_in[2], (const float *)L->attn_v_inp_norm.dev, eng->d_b_inp[2], n_embd, ncols, eps);
                norm_in[0] = eng->d_b_inp[0];
                norm_in[1] = eng->d_b_inp[1];
                norm_in[2] = eng->d_b_inp[2];
            }
        }
    }

    // Self-attention projections + shortconvs
    const float *k_dyn = NULL;
    const float *v_dyn = NULL;

    if (exact) {
        inkling2_mat_vec_q8_0_f32_ncols(L->wq.dev,        norm_in[0], eng->d_b_q,    n_embd, q_dim, ncols);
        inkling2_mat_vec_q8_0_f32_ncols(L->attn_rel.dev,  norm_in[0], eng->d_b_r,    n_embd, n_rel * n_head, ncols);
        inkling2_mat_vec_q8_0_f32_ncols(L->wqkv_gate.dev, norm_in[0], eng->d_b_gate, n_embd, q_dim, ncols);

        inkling2_mat_vec_q8_0_f32_ncols(L->wk.dev, norm_in[1], eng->d_b_k, n_embd, kv_dim, ncols);
        if (!is_swa) {
            inkling2_mat_vec_bf16_f32_ncols(L->attn_k_conv_proj.dev, norm_in[1], eng->d_b_k_dyn,
                                            n_embd, n_conv * n_kv, ncols);
            k_dyn = eng->d_b_k_dyn;
        }
        inkling2_shortconv_step_f32_ncols(eng->d_b_k, (const float *)L->attn_k_conv.dev, k_dyn,
                                          k_conv_st, k_snap_st, conv_floats,
                                          eng->d_b_k, kv_dim, n_conv, n_kv, ncols);

        inkling2_mat_vec_q8_0_f32_ncols(L->wv.dev, norm_in[2], eng->d_b_v, n_embd, kv_dim, ncols);
        if (!is_swa) {
            inkling2_mat_vec_bf16_f32_ncols(L->attn_v_conv_proj.dev, norm_in[2], eng->d_b_v_dyn,
                                            n_embd, n_conv * n_kv, ncols);
            v_dyn = eng->d_b_v_dyn;
        }
        inkling2_shortconv_step_f32_ncols(eng->d_b_v, (const float *)L->attn_v_conv.dev, v_dyn,
                                          v_conv_st, v_snap_st, conv_floats,
                                          eng->d_b_v, kv_dim, n_conv, n_kv, ncols);
    } else {
        if (!attn_xq8_ready) {
            inkling2_quantize_q8_1_ncols(norm_in[0], eng->d_b_xq8, n_embd, ncols);
        }
        inkling2_mat_vec_q8_0_q8_1_ncols(L->wq.dev,        eng->d_b_xq8, eng->d_b_q,    n_embd, q_dim, ncols);
        inkling2_mat_vec_q8_0_q8_1_ncols(L->attn_rel.dev,  eng->d_b_xq8, eng->d_b_r,    n_embd, n_rel * n_head, ncols);
        inkling2_mat_vec_q8_0_q8_1_ncols(L->wqkv_gate.dev, eng->d_b_xq8, eng->d_b_gate, n_embd, q_dim, ncols);

        if (norm_in[1] != norm_in[0]) {
            inkling2_quantize_q8_1_ncols(norm_in[1], eng->d_b_xq8, n_embd, ncols);
        }
        inkling2_mat_vec_q8_0_q8_1_ncols(L->wk.dev, eng->d_b_xq8, eng->d_b_k, n_embd, kv_dim, ncols);
        if (!is_swa) {
            inkling2_mat_vec_bf16_f32_ncols(L->attn_k_conv_proj.dev, norm_in[1], eng->d_b_k_dyn,
                                            n_embd, n_conv * n_kv, ncols);
            k_dyn = eng->d_b_k_dyn;
        }
        inkling2_shortconv_step_f32_ncols(eng->d_b_k, (const float *)L->attn_k_conv.dev, k_dyn,
                                          k_conv_st, k_snap_st, conv_floats,
                                          eng->d_b_k, kv_dim, n_conv, n_kv, ncols);

        if (norm_in[2] != norm_in[1]) {
            inkling2_quantize_q8_1_ncols(norm_in[2], eng->d_b_xq8, n_embd, ncols);
        }
        inkling2_mat_vec_q8_0_q8_1_ncols(L->wv.dev, eng->d_b_xq8, eng->d_b_v, n_embd, kv_dim, ncols);
        if (!is_swa) {
            inkling2_mat_vec_bf16_f32_ncols(L->attn_v_conv_proj.dev, norm_in[2], eng->d_b_v_dyn,
                                            n_embd, n_conv * n_kv, ncols);
            v_dyn = eng->d_b_v_dyn;
        }
        inkling2_shortconv_step_f32_ncols(eng->d_b_v, (const float *)L->attn_v_conv.dev, v_dyn,
                                          v_conv_st, v_snap_st, conv_floats,
                                          eng->d_b_v, kv_dim, n_conv, n_kv, ncols);
    }

    // Clip, norm V, and apply per-column tau on global layers
    inkling2_l2_clip_heads_f32_ncols(eng->d_b_q, (const float *)L->attn_q_clip.dev, eng->d_b_q,
                                     head_dim, n_head, m->qk_clip, eng->d_b_tau, is_swa ? 0 : 1, ncols);
    inkling2_l2_clip_heads_f32_ncols(eng->d_b_k, NULL, eng->d_b_k,
                                     head_dim, n_kv, m->qk_clip, eng->d_b_tau, 0, ncols);
    inkling2_rmsnorm_f32(eng->d_b_v, NULL, eng->d_b_v, head_dim, n_kv * ncols, eps);
    inkling2_l2_clip_heads_f32_ncols(eng->d_b_r, (const float *)L->attn_rel_clip.dev, eng->d_b_r,
                                     n_rel, n_head, m->relative_clip, eng->d_b_tau, is_swa ? 0 : 1, ncols);

    // Sinks
    inkling2_mat_vec_bf16_f32_ncols(L->attn_sink_proj.dev, norm_in[0], eng->d_b_sinks, n_embd, n_head, ncols);

    // Causal attention + KV store + output sigmoid gate across columns (reads device-resident d_pos)
    inkling2_attn_f32_ncols_dev_kv(
        eng->d_b_q, eng->d_b_k, eng->d_b_v, eng->d_b_r,
        (const float *)L->attn_rel_bias.dev, eng->d_b_sinks, eng->d_b_gate,
        eng->d_k_slots[il], eng->d_v_slots[il],
        eng->d_k_scale_slots[il], eng->d_v_scale_slots[il],
        eng->kv_type,
        eng->d_b_attn_out,
        n_head, n_kv, head_dim, n_rel, n_extent, eng->kv_cap[il], is_swa ? 1 : 0, eng->d_pos, ncols);

    // Output projection + post-attention shortconv
    if (exact) {
        inkling2_mat_vec_q8_0_f32_ncols(L->wo.dev, eng->d_b_attn_out, eng->d_b_tmp, q_dim, n_embd, ncols);
    } else {
        inkling2_quantize_q8_1_ncols(eng->d_b_attn_out, eng->d_b_xq8, q_dim, ncols);
        inkling2_mat_vec_q8_0_q8_1_ncols(L->wo.dev, eng->d_b_xq8, eng->d_b_tmp, q_dim, n_embd, ncols);
    }
    inkling2_shortconv_step_f32_ncols(eng->d_b_tmp, (const float *)L->attn_post_conv.dev, NULL,
                                      a_conv_st, a_snap_st, conv_floats,
                                      eng->d_b_tmp, n_embd, n_conv, 1, ncols);

    // Block boundary: push layer input into blocks at ip % block_size == 0
    int ffn_n_blocks = n_blocks;
    const int is_boundary = (ip % (int)m->attn_res_block_size == 0);
    int ffn_xq8_ready = 0;

    if (fused_mix) {
        const float *d_last_a = is_boundary ? eng->d_b_tmp : d_layer_in;
        const float *d_last_b = is_boundary ? NULL : eng->d_b_tmp;
        if (is_boundary) {
            CUDA_CHECK(cudaMemcpyAsync(eng->d_b_blocks + (size_t)n_blocks * ncols * n_embd,
                                       d_layer_in,
                                       (size_t)ncols * n_embd * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            ffn_n_blocks++;
        }
        if (!(d_messages && loop)) {
            const float *nw[1] = { (const float *)L->ffn_norm.dev };
            float       *no[1] = { eng->d_b_norm_x };
            void *xq8_dst = exact ? NULL : eng->d_b_xq8;
            run_mix_fused_ncols(eng, eng->d_b_blocks, ffn_n_blocks, d_last_a, d_last_b, eng->d_b_ffn_inp,
                                (const float *)L->ffn_res_query.dev, nw, no, xq8_dst, 1, ncols);
            ffn_xq8_ready = !exact;
        } else {
            float *mix_out[1] = { eng->d_b_mixed };
            run_mix_fused_ncols(eng, eng->d_b_blocks, ffn_n_blocks, d_last_a, d_last_b, eng->d_b_ffn_inp,
                                (const float *)L->ffn_res_query.dev, NULL, mix_out, NULL, 1, ncols);
            inkling2_loop_control_f32_ncols(
                eng->d_b_mixed,
                d_messages + (size_t)INKLING2_LOOP_CTRL_FFN * ncols * n_embd,
                (const float *)loop->ctrl_down[INKLING2_LOOP_CTRL_FFN].dev,
                (const float *)loop->ctrl_gain[INKLING2_LOOP_CTRL_FFN].dev,
                (const float *)loop->ctrl_forget[INKLING2_LOOP_CTRL_FFN].dev,
                eng->d_b_inp[0],
                eng->d_b_ctrl_scratch,
                n_embd,
                (int)m->loop_gate_rank,
                eps,
                ncols);
            inkling2_rmsnorm_f32(eng->d_b_inp[0], (const float *)L->ffn_norm.dev, eng->d_b_norm_x, n_embd, ncols, eps);
        }
    } else {
        if (is_boundary) {
            CUDA_CHECK(cudaMemcpyAsync(eng->d_b_blocks + (size_t)n_blocks * ncols * n_embd,
                                       d_layer_in,
                                       (size_t)ncols * n_embd * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            ffn_n_blocks++;
            CUDA_CHECK(cudaMemcpyAsync(eng->d_b_ffn_inp, eng->d_b_tmp,
                                       (size_t)ncols * n_embd * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
        } else {
            inkling2_add_vec_f32(d_layer_in, eng->d_b_tmp, eng->d_b_ffn_inp, ncols * n_embd);
        }

        // MoE FFN pre-norm & router
        run_mix_blocks_ncols(eng, eng->d_b_blocks, ffn_n_blocks, eng->d_b_ffn_inp,
                             (const float *)L->ffn_res_query.dev, eng->d_b_mixed, 1, ncols);
        const float *ffn_pre_norm = eng->d_b_mixed;
        if (d_messages && loop) {
            inkling2_loop_control_f32_ncols(
                eng->d_b_mixed,
                d_messages + (size_t)INKLING2_LOOP_CTRL_FFN * ncols * n_embd,
                (const float *)loop->ctrl_down[INKLING2_LOOP_CTRL_FFN].dev,
                (const float *)loop->ctrl_gain[INKLING2_LOOP_CTRL_FFN].dev,
                (const float *)loop->ctrl_forget[INKLING2_LOOP_CTRL_FFN].dev,
                eng->d_b_inp[0],
                eng->d_b_ctrl_scratch,
                n_embd,
                (int)m->loop_gate_rank,
                eps,
                ncols);
            ffn_pre_norm = eng->d_b_inp[0];
        }
        inkling2_rmsnorm_f32(ffn_pre_norm, (const float *)L->ffn_norm.dev, eng->d_b_norm_x, n_embd, ncols, eps);
    }

    inkling2_router_top8_f32_ncols(
        eng->d_b_norm_x,
        (const float *)L->ffn_gate_inp.dev,
        (const float *)L->ffn_exp_probs_b.dev,
        eng->d_b_topk_ids,
        eng->d_b_topk_w,
        n_embd,
        (int)m->expert_count,
        k_used,
        m->expert_weights_scale,
        ncols);

    if (!exact && !ffn_xq8_ready) {
        inkling2_quantize_q8_1_ncols(eng->d_b_norm_x, eng->d_b_xq8, n_embd, ncols);
    }

    if (copy_to_host) {
        CUDA_CHECK(cudaMemcpyAsync(eng->h_b_topk_ids, eng->d_b_topk_ids,
                                   (size_t)ncols * k_used * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->h_b_topk_w, eng->d_b_topk_w,
                                   (size_t)ncols * k_used * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->h_b_norm_x, eng->d_b_norm_x,
                                   (size_t)ncols * n_embd * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
}

static void run_batch_layer_post_moe(inkling2_engine_t *eng, int il, int ncols) {
    const inkling2_model_t *m = eng->model;
    const int phys = inkling2_layer_phys(m, il);
    const inkling2_layer_t *L = &m->layers[phys];

    const int n_embd   = (int)m->embedding_length;
    const int n_kv     = (int)m->head_count_kv;
    const int head_dim = (int)m->head_dim;
    const int kv_dim   = n_kv * head_dim;
    const int n_conv   = (int)m->shortconv_l_cache;
    const int n_past   = n_conv - 1;

    const size_t slot_floats = (size_t)m->sconv_channels * n_past;
    const size_t conv_floats = (size_t)m->n_slots * slot_floats;
    float *conv_slot  = eng->d_conv_state + (size_t)il * slot_floats;
    float *snap_slot0 = eng->d_conv_snap  + (size_t)il * slot_floats;
    float *f_conv_st  = conv_slot  + (size_t)(2 * kv_dim + n_embd) * n_past;
    float *f_snap_st  = snap_slot0 + (size_t)(2 * kv_dim + n_embd) * n_past;

    if (fused_epilogue_enabled()) {
        inkling2_moe_epilogue_f32_ncols(eng->d_b_moe_out, eng->d_b_cpu_out, eng->d_b_has_cpu, eng->d_b_ffn_inp,
                                        (const float *)L->ffn_post_conv.dev, f_conv_st, f_snap_st, conv_floats,
                                        eng->d_b_cur, n_embd, n_conv, ncols);
    } else {
        inkling2_shortconv_step_f32_ncols(eng->d_b_moe_out, (const float *)L->ffn_post_conv.dev, NULL,
                                          f_conv_st, f_snap_st, conv_floats,
                                          eng->d_b_moe_out, n_embd, n_conv, 1, ncols);
        inkling2_add_vec_f32(eng->d_b_ffn_inp, eng->d_b_moe_out, eng->d_b_cur, ncols * n_embd);
    }
}

static void run_batch_layer(
        inkling2_engine_t           *eng,
        int                          visit,
        int                          il,
        int                          ip,
        int                         *n_blocks,
        int                          n_bank,
        const inkling2_loop_layer_t *loop,
        int                          ncols) {
    if (visit < 0 || visit >= INKLING2_MAX_SLOTS) {
        fprintf(stderr, "[INKLING2] ERROR: visit=%d out of range [0, %d)\n", visit, INKLING2_MAX_SLOTS);
        abort();
    }
    if (ncols < 1 || ncols > INKLING2_MAX_BATCH) {
        fprintf(stderr, "[INKLING2] ERROR: ncols=%d out of range [1, %d]\n", ncols, INKLING2_MAX_BATCH);
        abort();
    }
    const inkling2_model_t *m = eng->model;
    const int phys = inkling2_layer_phys(m, il);
    const int n_embd = (int)m->embedding_length;
    const int exact = tuff_exact();
    const int is_boundary = (ip % (int)m->attn_res_block_size == 0);
    if (is_boundary && *n_blocks >= INKLING2_MAX_BLOCKS_HIST) {
        fprintf(stderr, "[INKLING2] ERROR: block history overflow (%d)\n", *n_blocks);
        abort();
    }
    const int next_n_blocks = *n_blocks + (is_boundary ? 1 : 0);
    cudaStream_t stream = eng->stream;

    // DSpark taps 0..2 capture d_b_cur BEFORE visits 5, 23, 41 (outside CUDA graphs)
    if (inkling2_dspark_active()) {
        const int tap_idx = dspark_tap_for_visit(visit);
        if (tap_idx >= 0) {
            for (int c = 0; c < ncols; ++c) {
                inkling2_dspark_stage_tap(c, tap_idx, eng->d_b_cur + (size_t)c * n_embd, stream);
            }
        }
    }

    // 1. Pre-MoE trunk (CUDA-graphed per (ncols, visit) when enabled)
    if (eng->use_graphs) {
        if (!eng->batch_pre_moe_captured[ncols][visit]) {
            cudaGraph_t graph = NULL;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run_batch_layer_pre_moe(eng, il, ip, *n_blocks, n_bank, loop, ncols, exact, 1);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&eng->batch_pre_moe_graphs[ncols][visit], graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            eng->batch_pre_moe_captured[ncols][visit] = 1;
        }
        CUDA_CHECK(cudaGraphLaunch(eng->batch_pre_moe_graphs[ncols][visit], stream));
    } else {
        run_batch_layer_pre_moe(eng, il, ip, *n_blocks, n_bank, loop, ncols, exact, 1);
    }
    *n_blocks = next_n_blocks;

    // 2. Wait for router ids, weights, and norm_x on pinned host memory, then execute MoE
    CUDA_CHECK(cudaStreamSynchronize(stream));
    run_batch_moe_ffn_exec(eng, phys, ncols, exact);

    // 3. Post-MoE epilogue (CUDA-graphed per (ncols, visit) when enabled)
    if (eng->use_graphs) {
        if (!eng->batch_post_moe_captured[ncols][visit]) {
            cudaGraph_t graph = NULL;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run_batch_layer_post_moe(eng, il, ncols);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&eng->batch_post_moe_graphs[ncols][visit], graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            eng->batch_post_moe_captured[ncols][visit] = 1;
        }
        CUDA_CHECK(cudaGraphLaunch(eng->batch_post_moe_graphs[ncols][visit], stream));
    } else {
        run_batch_layer_post_moe(eng, il, ncols);
    }
}

static void run_batch_layer_doorbell(
        inkling2_engine_t           *eng,
        int                          visit,
        int                          il,
        int                          ip,
        int                         *n_blocks,
        int                          n_bank,
        const inkling2_loop_layer_t *loop,
        int                          ncols,
        int                          exact,
        int                          dspark_on) {
    const inkling2_model_t *m = eng->model;
    const int phys = inkling2_layer_phys(m, il);
    const inkling2_layer_t *L = &m->layers[phys];
    const int n_embd = (int)m->embedding_length;
    const int is_boundary = (ip % (int)m->attn_res_block_size == 0);
    if (is_boundary && *n_blocks >= INKLING2_MAX_BLOCKS_HIST) {
        fprintf(stderr, "[INKLING2] ERROR: block history overflow (%d)\n", *n_blocks);
        abort();
    }
    const int next_n_blocks = *n_blocks + (is_boundary ? 1 : 0);
    cudaStream_t stream = eng->stream;

    if (dspark_on) {
        const int tap_idx = dspark_tap_for_visit(visit);
        if (tap_idx >= 0) {
            for (int c = 0; c < ncols; ++c) {
                inkling2_dspark_stage_tap(c, tap_idx, eng->d_b_cur + (size_t)c * n_embd, stream);
            }
        }
    }

    run_batch_layer_pre_moe(eng, il, ip, *n_blocks, n_bank, loop, ncols, exact, 0);
    *n_blocks = next_n_blocks;

    inkling2_doorbell_moe_step(
        visit,
        phys,
        (int)L->ffn_gate_up_exps.info.type,
        (int)m->expert_count,
        (int)m->expert_used_count,
        ncols,
        exact,
        n_embd,
        (int)m->expert_ffn_length,
        m->situ_beta,
        m->situ_linear_beta,
        eng->d_layer_pools,
        eng->d_slot_of,
        eng->d_b_topk_ids,
        eng->d_b_topk_w,
        eng->d_b_norm_x,
        exact ? NULL : eng->d_b_xq8,
        eng->d_b_moe_act,
        eng->d_b_moe_act_q8,
        eng->d_b_moe_out,
        eng->d_bell,
        eng->d_bell_x,
        eng->d_bell_out,
        eng->d_seq_dev,
        eng->d_db_plan,
        eng->db_watchdog_ns);

    run_batch_layer_post_moe(eng, il, ncols);
}

static void run_batch_48_visits_doorbell(inkling2_engine_t *eng, int ncols, int exact, int dspark_on) {
    const inkling2_model_t *m = eng->model;
    const int n_embd = (int)m->embedding_length;
    const int start  = (int)m->loop_start;
    const int end    = (int)m->loop_end;
    const int n_phys = (int)m->block_count;
    cudaStream_t stream = eng->stream;

    int n_blocks = 0;
    int visit    = 0;

    for (int il = 0; il < start; ++il) {
        run_batch_layer_doorbell(eng, visit++, il, il, &n_blocks, 0, NULL, ncols, exact, dspark_on);
    }

    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_prelude, eng->d_b_cur, (size_t)ncols * n_embd * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    const int prelude_n_blocks = n_blocks;

    int n_bank = 0;
    for (uint32_t pass = 0; pass < m->loop_count; ++pass) {
        if (pass > 0) {
            const int bank_start = prelude_n_blocks + 1;
            n_bank = n_blocks - bank_start;
            if (n_bank < 0) n_bank = 0;
            if (n_bank > 0) {
                CUDA_CHECK(cudaMemcpyAsync(eng->d_b_bank,
                                           eng->d_b_blocks + (size_t)bank_start * ncols * n_embd,
                                           (size_t)n_bank * ncols * n_embd * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(eng->d_b_bank_out, eng->d_b_cur, (size_t)ncols * n_embd * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_b_cur, eng->d_b_prelude, (size_t)ncols * n_embd * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            n_blocks = prelude_n_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = (pass == 0) ? ip : (n_phys + (int)(pass - 1) * (end - start) + (ip - start));
            const inkling2_loop_layer_t *loop = (pass == 0) ? NULL : &m->loop_layers[ip - start];
            run_batch_layer_doorbell(eng, visit++, il, ip, &n_blocks, n_bank, loop, ncols, exact, dspark_on);
        }
    }

    for (int il = end; il < n_phys; ++il) {
        run_batch_layer_doorbell(eng, visit++, il, il, &n_blocks, 0, NULL, ncols, exact, dspark_on);
    }
}

static int run_batch_chunk(
        inkling2_engine_t *eng,
        const int32_t     *tokens,
        int                ncols,
        int                pos0,
        int                need_head,
        int                is_spec_verify,
        int32_t           *argmax_out,
        float             *logits_out) {
    const inkling2_model_t *m = eng->model;
    const int   n_embd = (int)m->embedding_length;
    const float eps    = m->rms_eps;
    const size_t vocab_u = (size_t)m->vocab_size_unpadded;
    const int   exact  = tuff_exact();
    const int   dspark_on = inkling2_dspark_active();
    cudaStream_t stream = eng->stream;
    inkling2_gpu_set_stream(stream);

    for (int c = 0; c < ncols; ++c) {
        const int pos = pos0 + c;
        eng->h_b_tau[c] = 1.0f + m->log_scale_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / (float)m->log_scale_floor));
    }
    *eng->h_pos = pos0;
    CUDA_CHECK(cudaMemcpyAsync(eng->d_pos, eng->h_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_tau, eng->h_b_tau, (size_t)ncols * sizeof(float),
                               cudaMemcpyHostToDevice, stream));

    // 1. Token embeddings + tok_norm
    if (m->tok_embd.dev != NULL) {
        for (int c = 0; c < ncols; ++c) {
            inkling2_embed_q8_0_f32(m->tok_embd.dev, tokens[c], eng->d_b_cur + (size_t)c * n_embd, n_embd);
        }
    } else {
        for (int c = 0; c < ncols; ++c) {
            const block_q8_0 *emb_row = (const block_q8_0 *)m->tok_embd.data + (size_t)tokens[c] * (n_embd / QK8_0);
            dequant_q8_0_row_f32(emb_row, eng->h_b_embd + (size_t)c * n_embd, n_embd);
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_cur, eng->h_b_embd, (size_t)ncols * n_embd * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
    }
    inkling2_rmsnorm_f32(eng->d_b_cur, (const float *)m->tok_norm.dev, eng->d_b_cur, n_embd, ncols, eps);

    int n_blocks = 0;
    int visit    = 0;
    const int start  = (int)m->loop_start;
    const int end    = (int)m->loop_end;
    const int n_phys = (int)m->block_count;

    if (eng->use_doorbell) {
        if (db_check_abort(eng) != 0) return -1;
        inkling2_expert_cache_sync_snapshot(eng->expert_cache, eng->d_slot_of, stream);
        db_arm(eng);
        if (!eng->batch_doorbell_captured[exact][ncols]) {
            cudaGraph_t graph = NULL;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run_batch_48_visits_doorbell(eng, ncols, exact, dspark_on);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&eng->batch_doorbell_graphs[exact][ncols], graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            eng->batch_doorbell_captured[exact][ncols] = 1;
        }
        CUDA_CHECK(cudaGraphLaunch(eng->batch_doorbell_graphs[exact][ncols], stream));
        n_blocks = compute_final_n_blocks(m);
        visit    = (int)m->n_slots;
    } else {
        // 2. Prelude (visits 0..5)
        for (int il = 0; il < start; ++il) {
            run_batch_layer(eng, visit++, il, il, &n_blocks, 0, NULL, ncols);
        }

        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_prelude, eng->d_b_cur, (size_t)ncols * n_embd * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        const int prelude_n_blocks = n_blocks;

        // 3. Looped core passes (visits 6..17, 18..29, 30..41)
        int n_bank = 0;
        for (uint32_t pass = 0; pass < m->loop_count; ++pass) {
            if (pass > 0) {
                const int bank_start = prelude_n_blocks + 1;
                n_bank = n_blocks - bank_start;
                if (n_bank < 0) n_bank = 0;
                if (n_bank > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_bank,
                                               eng->d_b_blocks + (size_t)bank_start * ncols * n_embd,
                                               (size_t)n_bank * ncols * n_embd * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream));
                }
                CUDA_CHECK(cudaMemcpyAsync(eng->d_b_bank_out, eng->d_b_cur, (size_t)ncols * n_embd * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(eng->d_b_cur, eng->d_b_prelude, (size_t)ncols * n_embd * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                n_blocks = prelude_n_blocks;
            }

            for (int ip = start; ip < end; ++ip) {
                const int il = (pass == 0) ? ip : (n_phys + (int)(pass - 1) * (end - start) + (ip - start));
                const inkling2_loop_layer_t *loop = (pass == 0) ? NULL : &m->loop_layers[ip - start];
                run_batch_layer(eng, visit++, il, ip, &n_blocks, n_bank, loop, ncols);
            }
        }

        // 4. Postlude (visits 42..47)
        for (int il = end; il < n_phys; ++il) {
            run_batch_layer(eng, visit++, il, il, &n_blocks, 0, NULL, ncols);
        }
    }

    // 5. Output norm + DSpark tap 3
    int out_xq8_ready = 0;
    if (need_head || dspark_on) {
        if (fused_mix_enabled()) {
            const float *nw[1] = { (const float *)m->output_norm.dev };
            float       *no[1] = { eng->d_b_norm_x };
            void *xq8_dst = (need_head && !tuff_exact()) ? eng->d_b_xq8 : NULL;
            run_mix_fused_ncols(eng, eng->d_b_blocks, n_blocks, eng->d_b_cur, NULL, NULL,
                                (const float *)m->output_res_query.dev, nw, no, xq8_dst, 1, ncols);
            out_xq8_ready = (xq8_dst != NULL);
        } else {
            run_mix_blocks_ncols(eng, eng->d_b_blocks, n_blocks, eng->d_b_cur,
                                 (const float *)m->output_res_query.dev, eng->d_b_mixed, 1, ncols);
            inkling2_rmsnorm_f32(eng->d_b_mixed, (const float *)m->output_norm.dev, eng->d_b_norm_x, n_embd, ncols, eps);
        }
        if (dspark_on) {
            for (int c = 0; c < ncols; ++c) {
                inkling2_dspark_stage_tap(c, 3, eng->d_b_norm_x + (size_t)c * n_embd, stream);
            }
            if (!is_spec_verify) {
                inkling2_dspark_commit_stage(ncols, pos0, stream);
            }
        }
    }

    // 6. LM head + softcap + argmax
    int stream_synced = 0;
    if (need_head) {
        if (exact) {
            inkling2_mat_vec_q8_0_f32_ncols(m->output.dev, eng->d_b_norm_x, eng->d_b_logits,
                                            n_embd, (int)vocab_u, ncols);
        } else {
            if (!out_xq8_ready) {
                inkling2_quantize_q8_1_ncols(eng->d_b_norm_x, eng->d_b_xq8, n_embd, ncols);
            }
            inkling2_mat_vec_q8_0_q8_1_ncols(m->output.dev, eng->d_b_xq8, eng->d_b_logits,
                                             n_embd, (int)vocab_u, ncols);
        }
        inkling2_logit_softcap_argmax_f32_ncols(eng->d_b_logits, eng->d_b_block_max, eng->d_b_block_idx,
                                                eng->d_b_best, (int)vocab_u, m->final_logit_softcapping, ncols);

        if (argmax_out) {
            CUDA_CHECK(cudaMemcpyAsync(eng->h_b_best, eng->d_b_best, (size_t)ncols * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
        }
        if (logits_out) {
            CUDA_CHECK(cudaMemcpyAsync(eng->h_b_logits, eng->d_b_logits,
                                       (size_t)ncols * vocab_u * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        stream_synced = 1;
        if (logits_out) {
            memcpy(logits_out, eng->h_b_logits, (size_t)ncols * vocab_u * sizeof(float));
        }
        if (argmax_out) {
            for (int c = 0; c < ncols; ++c) {
                argmax_out[c] = eng->h_b_best[c];
            }
        }
    }

    const int plato_active = (g_inkling2_plato_capture || g_inkling2_plato_inject_slot >= 0);
    if (eng->use_doorbell && !plato_active) {
        if (!stream_synced) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        db_disarm(eng);
        if (db_check_abort(eng) != 0) {
            return -1;
        }
        inkling2_expert_cache_post_forward_visits(
            eng->expert_cache, eng->h_bell->visit_log, visit, eng->cpu_admit);
    }

    for (int c = 0; c < ncols; ++c) {
        inkling2_expert_cache_step(eng->expert_cache);
    }
    return 0;
}

int inkling2_engine_forward_batch(
        inkling2_engine_t *eng,
        const int32_t     *tokens,
        int                n,
        int                pos0,
        int32_t           *argmax_out,
        float             *logits_out) {
    if (!eng || !eng->model || !tokens || n < 1) return -1;
    const inkling2_model_t *m = eng->model;
    if (pos0 < 0 || pos0 + n > eng->max_context_len) {
        fprintf(stderr, "[INKLING2] ERROR: batch positions [%d, %d) outside [0, %d)\n",
                pos0, pos0 + n, eng->max_context_len);
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= m->vocab_size) {
            fprintf(stderr, "[INKLING2] ERROR: token=%d outside [0, %u)\n", tokens[i], m->vocab_size);
            return -1;
        }
    }

    if (pos0 == 0 && inkling2_dspark_active()) {
        inkling2_dspark_reset();
    }

    const int need_all_heads = (logits_out != NULL || argmax_out != NULL) ? 1 : 0;
    if (n == 1) {
        int32_t tok = forward_token_internal(eng, tokens[0], pos0, need_all_heads, 0, logits_out);
        if (tok < 0) return -1;
        if (argmax_out) argmax_out[0] = tok;
        eng->last_batch_n = 1;
        return 0;
    }
    if (inkling2_kv_ensure(eng, pos0 + n - 1) != 0) return -1;

    const size_t vocab_u = (size_t)m->vocab_size_unpadded;
    const int is_spec_verify = (argmax_out != NULL && n <= INKLING2_MAX_BATCH) ? 1 : 0;

    for (int off = 0; off < n; ) {
        int chunk = n - off;
        if (chunk > INKLING2_MAX_BATCH) chunk = INKLING2_MAX_BATCH;

        if (chunk == 1) {
            float *row = logits_out ? (logits_out + (size_t)off * vocab_u) : NULL;
            int32_t tok = forward_token_internal(eng, tokens[off], pos0 + off, need_all_heads, 0, row);
            if (tok < 0) {
                eng->last_batch_n = 0;
                return -1;
            }
            if (argmax_out) argmax_out[off] = tok;
        } else {
            int rc = run_batch_chunk(
                eng,
                tokens + off,
                chunk,
                pos0 + off,
                need_all_heads,
                is_spec_verify,
                argmax_out ? (argmax_out + off) : NULL,
                logits_out ? (logits_out + (size_t)off * vocab_u) : NULL);
            if (rc != 0) {
                eng->last_batch_n = 0;
                return -1;
            }
        }
        off += chunk;
    }

    eng->last_batch_n = (n <= INKLING2_MAX_BATCH) ? n : 0;
    return 0;
}

int inkling2_engine_rollback(inkling2_engine_t *eng, int n_keep) {
    if (!eng || !eng->model || n_keep < 1 || n_keep > eng->last_batch_n) return -1;
    if (n_keep < eng->last_batch_n) {
        const inkling2_model_t *m = eng->model;
        const size_t n_past = (size_t)(m->shortconv_l_cache - 1);
        const size_t conv_floats = (size_t)m->n_slots * m->sconv_channels * n_past;
        cudaStream_t stream = eng->stream;
        CUDA_CHECK(cudaMemcpyAsync(
            eng->d_conv_state,
            eng->d_conv_snap + (size_t)(n_keep - 1) * conv_floats,
            conv_floats * sizeof(float),
            cudaMemcpyDeviceToDevice,
            stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    eng->last_batch_n = n_keep;
    return 0;
}

// -----------------------------------------------------------------------------
// Chunked prompt prefill (Tensor-Core dense GEMM + 2-bank pipelined MoE)
// -----------------------------------------------------------------------------
typedef struct {
    int                     chunk_cap;
    int                     max_blocks;
    void                   *d_slab;
    float                  *d_cur;
    float                  *d_ffn_inp;
    float                  *d_prelude;
    float                  *d_bank_out;
    float                  *d_blocks;
    float                  *d_bank;
    float                  *d_messages;
    float                  *d_mixed;
    float                  *d_inp[3];
    float                  *d_norm_x;
    float                  *d_q;
    float                  *d_k;
    float                  *d_v;
    float                  *d_r;
    float                  *d_k_dyn;
    float                  *d_v_dyn;
    float                  *d_sinks;
    float                  *d_gate;
    float                  *d_attn_out;
    float                  *d_tmp;
    float                  *d_moe_out; // aliases d_tmp
    float                  *d_router_logits;
    float                  *d_tau;
    float                  *d_ctrl_scratch;
    float                  *d_mix_scratch;
    float                  *d_taps; // [4, chunk_cap, n_embd] when dspark_on

    float                  *h_embd;
    float                  *h_tau;
    float                  *h_router_logits;
    int                    *h_topk_ids;
    float                  *h_topk_w;
    int                    *h_slots;
    int                    *h_miss_ids;
    const void            **d_gate_ptrs;
    const void            **d_down_ptrs;
    const void            **h_gate_ptrs;
    const void            **h_down_ptrs;
    int                    *h_pf_counts;
    tuff_prefill_moe_ctx_t *moe_ctx;
} inkling2_prefill_ws_t;

static void prefill_ws_free(inkling2_prefill_ws_t *ws) {
    if (!ws) return;
    if (ws->moe_ctx)         tuff_prefill_moe_ctx_free(ws->moe_ctx);
    if (ws->d_slab)          cudaFree(ws->d_slab);
    if (ws->h_embd)          cudaFreeHost(ws->h_embd);
    if (ws->h_tau)           cudaFreeHost(ws->h_tau);
    if (ws->h_router_logits) cudaFreeHost(ws->h_router_logits);
    free(ws->h_topk_ids);
    free(ws->h_topk_w);
    free(ws->h_slots);
    free(ws->h_miss_ids);
    free(ws->d_gate_ptrs);
    free(ws->d_down_ptrs);
    free(ws->h_gate_ptrs);
    free(ws->h_down_ptrs);
    free(ws->h_pf_counts);
    memset(ws, 0, sizeof(*ws));
}

static size_t prefill_ws_slab_bytes(
        const inkling2_model_t *m,
        int                     chunk_cap,
        int                     dspark_on,
        int                     max_blocks,
        size_t                 *out_off_cur,
        size_t                 *out_off_prelude,
        size_t                 *out_off_bank_out,
        size_t                 *out_off_blocks,
        size_t                 *out_off_bank,
        size_t                 *out_off_messages,
        size_t                 *out_off_inp0,
        size_t                 *out_off_inp1,
        size_t                 *out_off_inp2,
        size_t                 *out_off_tau,
        size_t                 *out_off_ctrl,
        size_t                 *out_off_mix,
        size_t                 *out_off_mixed_att,
        size_t                 *out_off_stage_union,
        size_t                 *out_off_taps,
        size_t                 *out_r_q,
        size_t                 *out_r_k,
        size_t                 *out_r_v,
        size_t                 *out_r_r,
        size_t                 *out_r_k_dyn,
        size_t                 *out_r_v_dyn,
        size_t                 *out_r_sinks,
        size_t                 *out_r_gate,
        size_t                 *out_r_tmp,
        size_t                 *out_r_ffn_inp,
        size_t                 *out_r_norm_x,
        size_t                 *out_r_rlogits) {
    const size_t S        = (size_t)chunk_cap;
    const size_t n_embd   = (size_t)m->embedding_length;
    const size_t n_head   = (size_t)m->head_count;
    const size_t n_kv     = (size_t)m->head_count_kv;
    const size_t head_dim = (size_t)m->head_dim;
    const size_t q_dim    = n_head * head_dim;
    const size_t kv_dim   = n_kv * head_dim;
    const size_t n_rel    = (size_t)m->relative_length;
    const size_t n_conv   = (size_t)m->shortconv_l_cache;
    const size_t n_exp    = (size_t)m->expert_count;
    const size_t rank     = (size_t)m->loop_gate_rank;

    size_t off = 0;
    #define WS_ALIGN(x) (((x) + 255u) & ~((size_t)255u))
    const size_t off_cur      = off; off += WS_ALIGN(S * n_embd * sizeof(float));
    const size_t off_prelude  = off; off += WS_ALIGN(S * n_embd * sizeof(float));
    const size_t off_bank_out = off; off += WS_ALIGN(S * n_embd * sizeof(float));
    const size_t off_blocks   = off; off += WS_ALIGN((size_t)max_blocks * S * n_embd * sizeof(float));
    const size_t off_bank     = off; off += WS_ALIGN((size_t)max_blocks * S * n_embd * sizeof(float));
    const size_t off_messages = off; off += WS_ALIGN(4u * S * n_embd * sizeof(float));
    const size_t off_inp0     = off; off += WS_ALIGN(S * n_embd * sizeof(float));
    const size_t off_inp1     = off; off += WS_ALIGN(S * n_embd * sizeof(float));
    const size_t off_inp2     = off; off += WS_ALIGN(S * n_embd * sizeof(float));
    const size_t off_tau      = off; off += WS_ALIGN(S * sizeof(float));
    const size_t off_ctrl     = off; off += WS_ALIGN(8u * (2u * n_embd + rank) * sizeof(float));
    const size_t off_mix      = off; off += WS_ALIGN(S * (32u + 4u * 32u) * sizeof(float));

    const size_t mix_bytes     = WS_ALIGN(3u * S * n_embd * sizeof(float));
    const size_t attnout_bytes = WS_ALIGN(S * q_dim * sizeof(float));
    const size_t off_mixed_att = off;
    off += (mix_bytes > attnout_bytes) ? mix_bytes : attnout_bytes;

    size_t attn_off = 0;
    const size_t r_q      = attn_off; attn_off += WS_ALIGN(S * q_dim * sizeof(float));
    const size_t r_k      = attn_off; attn_off += WS_ALIGN(S * kv_dim * sizeof(float));
    const size_t r_v      = attn_off; attn_off += WS_ALIGN(S * kv_dim * sizeof(float));
    const size_t r_r      = attn_off; attn_off += WS_ALIGN(S * n_head * n_rel * sizeof(float));
    const size_t r_k_dyn  = attn_off; attn_off += WS_ALIGN(S * n_conv * n_kv * sizeof(float));
    const size_t r_v_dyn  = attn_off; attn_off += WS_ALIGN(S * n_conv * n_kv * sizeof(float));
    const size_t r_sinks  = attn_off; attn_off += WS_ALIGN(S * n_head * sizeof(float));
    const size_t r_gate   = attn_off; attn_off += WS_ALIGN(S * q_dim * sizeof(float));

    size_t ffn_off = 0;
    const size_t r_tmp     = ffn_off; ffn_off += WS_ALIGN(S * n_embd * sizeof(float));
    const size_t r_ffn_inp = ffn_off; ffn_off += WS_ALIGN(S * n_embd * sizeof(float));
    const size_t r_norm_x  = ffn_off; ffn_off += WS_ALIGN(S * n_embd * sizeof(float));
    const size_t r_rlogits = ffn_off; ffn_off += WS_ALIGN(S * n_exp * sizeof(float));

    const size_t off_stage_union = off;
    off += (attn_off > ffn_off) ? attn_off : ffn_off;

    const size_t off_taps = off;
    if (dspark_on) {
        off += WS_ALIGN(4u * S * n_embd * sizeof(float));
    }
    #undef WS_ALIGN

    if (out_off_cur)         *out_off_cur         = off_cur;
    if (out_off_prelude)     *out_off_prelude     = off_prelude;
    if (out_off_bank_out)    *out_off_bank_out    = off_bank_out;
    if (out_off_blocks)      *out_off_blocks      = off_blocks;
    if (out_off_bank)        *out_off_bank        = off_bank;
    if (out_off_messages)    *out_off_messages    = off_messages;
    if (out_off_inp0)        *out_off_inp0        = off_inp0;
    if (out_off_inp1)        *out_off_inp1        = off_inp1;
    if (out_off_inp2)        *out_off_inp2        = off_inp2;
    if (out_off_tau)         *out_off_tau         = off_tau;
    if (out_off_ctrl)        *out_off_ctrl        = off_ctrl;
    if (out_off_mix)         *out_off_mix         = off_mix;
    if (out_off_mixed_att)   *out_off_mixed_att   = off_mixed_att;
    if (out_off_stage_union) *out_off_stage_union = off_stage_union;
    if (out_off_taps)        *out_off_taps        = off_taps;
    if (out_r_q)             *out_r_q             = r_q;
    if (out_r_k)             *out_r_k             = r_k;
    if (out_r_v)             *out_r_v             = r_v;
    if (out_r_r)             *out_r_r             = r_r;
    if (out_r_k_dyn)         *out_r_k_dyn         = r_k_dyn;
    if (out_r_v_dyn)         *out_r_v_dyn         = r_v_dyn;
    if (out_r_sinks)         *out_r_sinks         = r_sinks;
    if (out_r_gate)          *out_r_gate          = r_gate;
    if (out_r_tmp)           *out_r_tmp           = r_tmp;
    if (out_r_ffn_inp)       *out_r_ffn_inp       = r_ffn_inp;
    if (out_r_norm_x)        *out_r_norm_x        = r_norm_x;
    if (out_r_rlogits)       *out_r_rlogits       = r_rlogits;
    return off;
}

static size_t prefill_ws_bytes(const inkling2_model_t *m, int chunk_cap, int dspark_on) {
    int max_blocks = compute_final_n_blocks(m);
    if (max_blocks < 1) max_blocks = 1;
    if (max_blocks > INKLING2_MAX_BLOCKS_HIST) max_blocks = INKLING2_MAX_BLOCKS_HIST;
    size_t slab = prefill_ws_slab_bytes(m, chunk_cap, dspark_on, max_blocks,
                                        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                        NULL, NULL, NULL, NULL, NULL, NULL,
                                        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                        NULL, NULL, NULL, NULL);
    size_t max_exp_bytes = 0;
    const size_t n_exp = (size_t)m->expert_count;
    for (uint32_t l = 0; l < m->block_count; ++l) {
        const inkling2_layer_t *L = &m->layers[l];
        size_t tot = (L->ffn_gate_up_exps.info.size_bytes / n_exp) +
                     (L->ffn_down_exps.info.size_bytes / n_exp);
        if (tot > max_exp_bytes) max_exp_bytes = tot;
    }
    size_t act_bytes  = (size_t)chunk_cap * (size_t)m->expert_used_count * (size_t)m->expert_ffn_length * sizeof(float);
    size_t bank_bytes = ((max_exp_bytes + 255u) & ~((size_t)255u)) + 768u;
    return slab + act_bytes + 2u * bank_bytes + (48ULL << 20);
}

static int prefill_ws_alloc(
        inkling2_prefill_ws_t  *ws,
        const inkling2_model_t *m,
        int                     chunk_cap,
        int                     dspark_on) {
    memset(ws, 0, sizeof(*ws));
    ws->chunk_cap = chunk_cap;

    int max_blocks = compute_final_n_blocks(m);
    if (max_blocks < 1) max_blocks = 1;
    if (max_blocks > INKLING2_MAX_BLOCKS_HIST) max_blocks = INKLING2_MAX_BLOCKS_HIST;
    ws->max_blocks = max_blocks;

    const size_t S        = (size_t)chunk_cap;
    const size_t n_embd   = (size_t)m->embedding_length;
    const size_t n_exp    = (size_t)m->expert_count;
    const size_t k_used   = (size_t)m->expert_used_count;

    size_t off_cur, off_prelude, off_bank_out, off_blocks, off_bank, off_messages;
    size_t off_inp0, off_inp1, off_inp2, off_tau, off_ctrl, off_mix;
    size_t off_mixed_att, off_stage_union, off_taps;
    size_t r_q, r_k, r_v, r_r, r_k_dyn, r_v_dyn, r_sinks, r_gate;
    size_t r_tmp, r_ffn_inp, r_norm_x, r_rlogits;
    size_t off = prefill_ws_slab_bytes(
        m, chunk_cap, dspark_on, max_blocks,
        &off_cur, &off_prelude, &off_bank_out, &off_blocks, &off_bank, &off_messages,
        &off_inp0, &off_inp1, &off_inp2, &off_tau, &off_ctrl, &off_mix,
        &off_mixed_att, &off_stage_union, &off_taps,
        &r_q, &r_k, &r_v, &r_r, &r_k_dyn, &r_v_dyn, &r_sinks, &r_gate,
        &r_tmp, &r_ffn_inp, &r_norm_x, &r_rlogits);

    if (cudaMalloc(&ws->d_slab, off) != cudaSuccess) {
        (void)cudaGetLastError();
        prefill_ws_free(ws);
        return -1;
    }
    char *base = (char *)ws->d_slab;
    ws->d_cur           = (float *)(base + off_cur);
    ws->d_ffn_inp       = (float *)(base + off_stage_union + r_ffn_inp);
    ws->d_prelude       = (float *)(base + off_prelude);
    ws->d_bank_out      = (float *)(base + off_bank_out);
    ws->d_blocks        = (float *)(base + off_blocks);
    ws->d_bank          = (float *)(base + off_bank);
    ws->d_messages      = (float *)(base + off_messages);
    ws->d_mixed         = (float *)(base + off_mixed_att);
    ws->d_inp[0]        = (float *)(base + off_inp0);
    ws->d_inp[1]        = (float *)(base + off_inp1);
    ws->d_inp[2]        = (float *)(base + off_inp2);
    ws->d_norm_x        = (float *)(base + off_stage_union + r_norm_x);
    ws->d_q             = (float *)(base + off_stage_union + r_q);
    ws->d_k             = (float *)(base + off_stage_union + r_k);
    ws->d_v             = (float *)(base + off_stage_union + r_v);
    ws->d_r             = (float *)(base + off_stage_union + r_r);
    ws->d_k_dyn         = (float *)(base + off_stage_union + r_k_dyn);
    ws->d_v_dyn         = (float *)(base + off_stage_union + r_v_dyn);
    ws->d_sinks         = (float *)(base + off_stage_union + r_sinks);
    ws->d_gate          = (float *)(base + off_stage_union + r_gate);
    ws->d_attn_out      = (float *)(base + off_mixed_att);
    ws->d_tmp           = (float *)(base + off_stage_union + r_tmp);
    ws->d_moe_out       = ws->d_tmp;
    ws->d_router_logits = (float *)(base + off_stage_union + r_rlogits);
    ws->d_tau           = (float *)(base + off_tau);
    ws->d_ctrl_scratch  = (float *)(base + off_ctrl);
    ws->d_mix_scratch   = (float *)(base + off_mix);
    ws->d_taps          = dspark_on ? (float *)(base + off_taps) : NULL;

    size_t max_exp_bytes = 0;
    for (uint32_t l = 0; l < m->block_count; ++l) {
        const inkling2_layer_t *L = &m->layers[l];
        size_t gu_b = L->ffn_gate_up_exps.info.size_bytes / n_exp;
        size_t dn_b = L->ffn_down_exps.info.size_bytes / n_exp;
        size_t tot  = gu_b + dn_b;
        if (tot > max_exp_bytes) max_exp_bytes = tot;
    }

    ws->moe_ctx = tuff_prefill_moe_ctx_create(
        chunk_cap, (int)k_used, (int)n_exp, (int)m->expert_ffn_length, max_exp_bytes);
    if (!ws->moe_ctx) {
        prefill_ws_free(ws);
        return -1;
    }

    if (cudaMallocHost((void **)&ws->h_embd, S * n_embd * sizeof(float)) != cudaSuccess ||
        cudaMallocHost((void **)&ws->h_tau, S * sizeof(float)) != cudaSuccess ||
        cudaMallocHost((void **)&ws->h_router_logits, S * n_exp * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        prefill_ws_free(ws);
        return -1;
    }

    ws->h_topk_ids  = (int *)malloc(S * k_used * sizeof(int));
    ws->h_topk_w    = (float *)malloc(S * k_used * sizeof(float));
    ws->h_slots     = (int *)malloc(S * k_used * sizeof(int));
    ws->h_miss_ids  = (int *)malloc(n_exp * sizeof(int));
    ws->d_gate_ptrs = (const void **)calloc(n_exp, sizeof(void *));
    ws->d_down_ptrs = (const void **)calloc(n_exp, sizeof(void *));
    ws->h_gate_ptrs = (const void **)calloc(n_exp, sizeof(void *));
    ws->h_down_ptrs = (const void **)calloc(n_exp, sizeof(void *));
    ws->h_pf_counts = (int *)calloc((size_t)m->block_count * n_exp, sizeof(int));
    if (!ws->h_topk_ids || !ws->h_topk_w || !ws->h_slots || !ws->h_miss_ids ||
        !ws->d_gate_ptrs || !ws->d_down_ptrs || !ws->h_gate_ptrs || !ws->h_down_ptrs || !ws->h_pf_counts) {
        prefill_ws_free(ws);
        return -1;
    }
    return 0;
}

static void run_prefill_mix_fused(
        const inkling2_model_t *m,
        const float            *d_base_blocks,
        int                     n_blocks,
        const float            *d_last_a,
        const float            *d_last_b,
        float                  *d_last_out,
        const float            *d_query,
        const float *const     *h_norm_w,
        float *const           *h_norm_out,
        int                     n_queries,
        int                     ncols) {
    const int n_embd = (int)m->embedding_length;
    const float *ptrs[INKLING2_MAX_BLOCKS_HIST + 1];
    for (int i = 0; i < n_blocks; ++i) {
        ptrs[i] = d_base_blocks + (size_t)i * ncols * n_embd;
    }
    ptrs[n_blocks] = d_last_a;
    inkling2_mix_rmsnorm_q8_1_f32_ncols(
        ptrs, n_blocks + 1, d_last_b ? d_last_a : NULL, d_last_b, d_last_out,
        d_query, h_norm_w, h_norm_out, NULL, n_embd, n_queries, m->rms_eps, ncols);
}

typedef struct {
    inkling2_expert_cache_t *ec;
    int                      phys_layer;
} ink_prefill_d2d_cb_t;

static void ink_prefill_on_miss_staged(
        void        *user,
        int          exp_id,
        const void  *d_gate,
        const void  *d_up,
        const void  *d_down,
        cudaStream_t stream) {
    (void)d_up;
    ink_prefill_d2d_cb_t *cb = (ink_prefill_d2d_cb_t *)user;
    inkling2_expert_cache_populate_from_dev(cb->ec, cb->phys_layer, exp_id, d_gate, d_down, stream);
}

static void run_prefill_layer(
        inkling2_engine_t           *eng,
        inkling2_prefill_ws_t       *ws,
        int                          visit,
        int                          il,
        int                          ip,
        int                         *n_blocks,
        int                          n_bank,
        const inkling2_loop_layer_t *loop,
        int                          c,
        int                          dspark_on) {
    const inkling2_model_t *m = eng->model;
    const int phys = inkling2_layer_phys(m, il);
    const inkling2_layer_t *L = &m->layers[phys];

    const bool  is_swa   = L->is_swa;
    const int   n_embd   = (int)m->embedding_length;
    const int   n_head   = (int)m->head_count;
    const int   n_kv     = (int)m->head_count_kv;
    const int   head_dim = (int)m->head_dim;
    const int   q_dim    = n_head * head_dim;
    const int   kv_dim   = n_kv * head_dim;
    const int   n_rel    = (int)m->relative_length;
    const int   n_conv   = (int)m->shortconv_l_cache;
    const int   n_extent = is_swa ? (int)m->sliding_window : (int)m->relative_extent;
    const int   n_past   = n_conv - 1;
    const int   n_exp    = (int)m->expert_count;
    const int   k_used   = (int)m->expert_used_count;
    const int   ffn_dim  = (int)m->expert_ffn_length;
    const float eps      = m->rms_eps;
    cudaStream_t stream  = eng->stream;

    if (dspark_on) {
        const int tap_idx = dspark_tap_for_visit(visit);
        if (tap_idx >= 0) {
            CUDA_CHECK(cudaMemcpyAsync(ws->d_taps + (size_t)tap_idx * c * n_embd, ws->d_cur,
                                       (size_t)c * n_embd * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }

    float *conv_slot = eng->d_conv_state + (size_t)il * m->sconv_channels * n_past;
    float *k_conv_st = conv_slot;
    float *v_conv_st = conv_slot + (size_t)kv_dim * n_past;
    float *a_conv_st = conv_slot + (size_t)(2 * kv_dim) * n_past;
    float *f_conv_st = conv_slot + (size_t)(2 * kv_dim + n_embd) * n_past;

    const float *d_messages = NULL;
    if (loop) {
        float *msg_out[4] = {
            ws->d_messages + (size_t)0 * c * n_embd,
            ws->d_messages + (size_t)1 * c * n_embd,
            ws->d_messages + (size_t)2 * c * n_embd,
            ws->d_messages + (size_t)3 * c * n_embd
        };
        run_prefill_mix_fused(m, ws->d_bank, n_bank, ws->d_bank_out, NULL, NULL,
                              (const float *)loop->msg_query.dev, NULL, msg_out,
                              INKLING2_LOOP_CTRL_COUNT, c);
        d_messages = ws->d_messages;
    }

    // Attention inputs
    const float *norm_in[3];
    if (L->attn_res_query.dev != NULL && !(d_messages && loop)) {
        const int n_q = is_swa ? 1 : 3;
        const float *nw[3];
        float       *no[3];
        if (is_swa) {
            nw[0] = (const float *)L->attn_norm.dev;
            no[0] = ws->d_inp[0];
        } else {
            nw[0] = (const float *)L->attn_q_inp_norm.dev;
            nw[1] = (const float *)L->attn_k_inp_norm.dev;
            nw[2] = (const float *)L->attn_v_inp_norm.dev;
            no[0] = ws->d_inp[0];
            no[1] = ws->d_inp[1];
            no[2] = ws->d_inp[2];
        }
        run_prefill_mix_fused(m, ws->d_blocks, *n_blocks, ws->d_cur, NULL, NULL,
                              (const float *)L->attn_res_query.dev, nw, no, n_q, c);
        if (is_swa) {
            norm_in[0] = norm_in[1] = norm_in[2] = ws->d_inp[0];
        } else {
            norm_in[0] = ws->d_inp[0];
            norm_in[1] = ws->d_inp[1];
            norm_in[2] = ws->d_inp[2];
        }
    } else {
        const float *raw_in[3] = { ws->d_cur, ws->d_cur, ws->d_cur };
        if (L->attn_res_query.dev != NULL) {
            const int n_q = is_swa ? 1 : 3;
            float *mix_out[3] = {
                ws->d_mixed + (size_t)0 * c * n_embd,
                ws->d_mixed + (size_t)1 * c * n_embd,
                ws->d_mixed + (size_t)2 * c * n_embd
            };
            run_prefill_mix_fused(m, ws->d_blocks, *n_blocks, ws->d_cur, NULL, NULL,
                                  (const float *)L->attn_res_query.dev, NULL, mix_out, n_q, c);
            if (is_swa) {
                raw_in[0] = raw_in[1] = raw_in[2] = ws->d_mixed;
            } else {
                raw_in[0] = ws->d_mixed + (size_t)0 * c * n_embd;
                raw_in[1] = ws->d_mixed + (size_t)1 * c * n_embd;
                raw_in[2] = ws->d_mixed + (size_t)2 * c * n_embd;
            }
        }

        if (d_messages && loop) {
            for (int j = 0; j < 3; ++j) {
                inkling2_loop_control_f32_ncols(
                    raw_in[j],
                    d_messages + (size_t)j * c * n_embd,
                    (const float *)loop->ctrl_down[j].dev,
                    (const float *)loop->ctrl_gain[j].dev,
                    (const float *)loop->ctrl_forget[j].dev,
                    ws->d_inp[j],
                    ws->d_ctrl_scratch,
                    n_embd,
                    (int)m->loop_gate_rank,
                    eps,
                    c);
            }
            if (is_swa) {
                for (int j = 0; j < 3; ++j) {
                    inkling2_rmsnorm_f32(ws->d_inp[j], (const float *)L->attn_norm.dev,
                                         ws->d_inp[j], n_embd, c, eps);
                    norm_in[j] = ws->d_inp[j];
                }
            } else {
                inkling2_rmsnorm_f32(ws->d_inp[0], (const float *)L->attn_q_inp_norm.dev, ws->d_inp[0], n_embd, c, eps);
                inkling2_rmsnorm_f32(ws->d_inp[1], (const float *)L->attn_k_inp_norm.dev, ws->d_inp[1], n_embd, c, eps);
                inkling2_rmsnorm_f32(ws->d_inp[2], (const float *)L->attn_v_inp_norm.dev, ws->d_inp[2], n_embd, c, eps);
                norm_in[0] = ws->d_inp[0];
                norm_in[1] = ws->d_inp[1];
                norm_in[2] = ws->d_inp[2];
            }
        } else {
            if (is_swa) {
                inkling2_rmsnorm_f32(raw_in[0], (const float *)L->attn_norm.dev, ws->d_inp[0], n_embd, c, eps);
                norm_in[0] = norm_in[1] = norm_in[2] = ws->d_inp[0];
            } else {
                inkling2_rmsnorm_f32(raw_in[0], (const float *)L->attn_q_inp_norm.dev, ws->d_inp[0], n_embd, c, eps);
                inkling2_rmsnorm_f32(raw_in[1], (const float *)L->attn_k_inp_norm.dev, ws->d_inp[1], n_embd, c, eps);
                inkling2_rmsnorm_f32(raw_in[2], (const float *)L->attn_v_inp_norm.dev, ws->d_inp[2], n_embd, c, eps);
                norm_in[0] = ws->d_inp[0];
                norm_in[1] = ws->d_inp[1];
                norm_in[2] = ws->d_inp[2];
            }
        }
    }

    // Attention projections (Tensor-Core FP16 GEMM) + K/V ShortConvs
    tuff_prefill_gemm_dense(L->wq.info.type, L->wq.dev, norm_in[0], ws->d_q, c, n_embd, q_dim, 0, stream);
    tuff_prefill_gemm_dense(L->attn_rel.info.type, L->attn_rel.dev, norm_in[0], ws->d_r, c, n_embd, n_rel * n_head, 0, stream);
    tuff_prefill_gemm_dense(L->wqkv_gate.info.type, L->wqkv_gate.dev, norm_in[0], ws->d_gate, c, n_embd, q_dim, 0, stream);

    const float *k_dyn = NULL;
    const float *v_dyn = NULL;
    tuff_prefill_gemm_dense(L->wk.info.type, L->wk.dev, norm_in[1], ws->d_k, c, n_embd, kv_dim, 0, stream);
    if (!is_swa) {
        tuff_prefill_gemm_dense(L->attn_k_conv_proj.info.type, L->attn_k_conv_proj.dev, norm_in[1], ws->d_k_dyn,
                                c, n_embd, n_conv * n_kv, 0, stream);
        k_dyn = ws->d_k_dyn;
    }
    inkling2_shortconv_step_f32_ncols(ws->d_k, (const float *)L->attn_k_conv.dev, k_dyn,
                                      k_conv_st, NULL, 0, ws->d_k, kv_dim, n_conv, n_kv, c);

    tuff_prefill_gemm_dense(L->wv.info.type, L->wv.dev, norm_in[2], ws->d_v, c, n_embd, kv_dim, 0, stream);
    if (!is_swa) {
        tuff_prefill_gemm_dense(L->attn_v_conv_proj.info.type, L->attn_v_conv_proj.dev, norm_in[2], ws->d_v_dyn,
                                c, n_embd, n_conv * n_kv, 0, stream);
        v_dyn = ws->d_v_dyn;
    }
    inkling2_shortconv_step_f32_ncols(ws->d_v, (const float *)L->attn_v_conv.dev, v_dyn,
                                      v_conv_st, NULL, 0, ws->d_v, kv_dim, n_conv, n_kv, c);

    // Clip, norm V, and apply per-token tau on global layers
    inkling2_l2_clip_heads_f32_ncols(ws->d_q, (const float *)L->attn_q_clip.dev, ws->d_q,
                                     head_dim, n_head, m->qk_clip, ws->d_tau, is_swa ? 0 : 1, c);
    inkling2_l2_clip_heads_f32_ncols(ws->d_k, NULL, ws->d_k,
                                     head_dim, n_kv, m->qk_clip, ws->d_tau, 0, c);
    inkling2_rmsnorm_f32(ws->d_v, NULL, ws->d_v, head_dim, n_kv * c, eps);
    inkling2_l2_clip_heads_f32_ncols(ws->d_r, (const float *)L->attn_rel_clip.dev, ws->d_r,
                                     n_rel, n_head, m->relative_clip, ws->d_tau, is_swa ? 0 : 1, c);

    // Sinks
    tuff_prefill_gemm_dense(L->attn_sink_proj.info.type, L->attn_sink_proj.dev, norm_in[0], ws->d_sinks,
                            c, n_embd, n_head, 0, stream);

    // Causal attention + KV store (pos0 passed as chunk start position)
    const int chunk_pos0 = (int)*eng->h_pos;
    inkling2_attn_prefill_f32_kv(
        ws->d_q, ws->d_k, ws->d_v, ws->d_r,
        (const float *)L->attn_rel_bias.dev, ws->d_sinks, ws->d_gate,
        eng->d_k_slots[il], eng->d_v_slots[il],
        eng->d_k_scale_slots[il], eng->d_v_scale_slots[il],
        eng->kv_type,
        ws->d_attn_out,
        n_head, n_kv, head_dim, n_rel, n_extent, eng->kv_cap[il], is_swa ? 1 : 0, chunk_pos0, c);

    // Output projection + post-attn shortconv
    tuff_prefill_gemm_dense(L->wo.info.type, L->wo.dev, ws->d_attn_out, ws->d_tmp, c, q_dim, n_embd, 0, stream);
    inkling2_shortconv_step_f32_ncols(ws->d_tmp, (const float *)L->attn_post_conv.dev, NULL,
                                      a_conv_st, NULL, 0, ws->d_tmp, n_embd, n_conv, 1, c);

    // Block boundary + FFN mix + FFN norm
    const int is_boundary = (ip % (int)m->attn_res_block_size == 0);
    if (is_boundary && *n_blocks >= ws->max_blocks) {
        fprintf(stderr, "[INKLING2] ERROR: prefill block history overflow (%d >= %d)\n", *n_blocks, ws->max_blocks);
        abort();
    }
    const float *d_last_a = is_boundary ? ws->d_tmp : ws->d_cur;
    const float *d_last_b = is_boundary ? NULL : ws->d_tmp;
    if (is_boundary) {
        CUDA_CHECK(cudaMemcpyAsync(ws->d_blocks + (size_t)(*n_blocks) * c * n_embd, ws->d_cur,
                                   (size_t)c * n_embd * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        (*n_blocks)++;
    }
    if (!(d_messages && loop)) {
        const float *nw[1] = { (const float *)L->ffn_norm.dev };
        float       *no[1] = { ws->d_norm_x };
        run_prefill_mix_fused(m, ws->d_blocks, *n_blocks, d_last_a, d_last_b, ws->d_ffn_inp,
                              (const float *)L->ffn_res_query.dev, nw, no, 1, c);
    } else {
        float *mix_out[1] = { ws->d_mixed };
        run_prefill_mix_fused(m, ws->d_blocks, *n_blocks, d_last_a, d_last_b, ws->d_ffn_inp,
                              (const float *)L->ffn_res_query.dev, NULL, mix_out, 1, c);
        inkling2_loop_control_f32_ncols(
            ws->d_mixed,
            d_messages + (size_t)INKLING2_LOOP_CTRL_FFN * c * n_embd,
            (const float *)loop->ctrl_down[INKLING2_LOOP_CTRL_FFN].dev,
            (const float *)loop->ctrl_gain[INKLING2_LOOP_CTRL_FFN].dev,
            (const float *)loop->ctrl_forget[INKLING2_LOOP_CTRL_FFN].dev,
            ws->d_inp[0],
            ws->d_ctrl_scratch,
            n_embd,
            (int)m->loop_gate_rank,
            eps,
            c);
        inkling2_rmsnorm_f32(ws->d_inp[0], (const float *)L->ffn_norm.dev, ws->d_norm_x, n_embd, c, eps);
    }

    // Router projection -> D2H -> bit-exact host top-k
    tuff_prefill_gemm_dense(L->ffn_gate_inp.info.type, L->ffn_gate_inp.dev, ws->d_norm_x, ws->d_router_logits,
                            c, n_embd, n_exp, 0, stream);
    CUDA_CHECK(cudaMemcpyAsync(ws->h_router_logits, ws->d_router_logits,
                               (size_t)c * n_exp * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    tuff_router_cfg_t rcfg;
    rcfg.n_experts    = n_exp;
    rcfg.top_k        = k_used;
    rcfg.mode         = TUFF_ROUTER_SIGMOID_BIAS_TOPK;
    rcfg.weight_scale = m->expert_weights_scale;
    rcfg.renorm       = 1;
    const float *bias_ptr = (const float *)L->ffn_exp_probs_b.data;
    for (int t = 0; t < c; ++t) {
        tuff_moe_router_topk(
            &rcfg,
            ws->h_router_logits + (size_t)t * n_exp,
            bias_ptr,
            ws->h_topk_ids + (size_t)t * k_used,
            ws->h_topk_w   + (size_t)t * k_used);
    }

    // Cache lookup & build per-expert hit/miss descriptor for tuff_prefill_moe_layer
    inkling2_expert_cache_t *ec = eng->expert_cache;
    inkling2_expert_cache_lookup_cpu(ec, phys, ws->h_topk_ids, c * k_used, ws->h_slots, stream);

    memset((void *)ws->d_gate_ptrs, 0, (size_t)n_exp * sizeof(void *));
    memset((void *)ws->d_down_ptrs, 0, (size_t)n_exp * sizeof(void *));
    int n_uniq_miss = 0;
    uint8_t miss_seen[256];
    if (n_exp <= (int)sizeof(miss_seen)) {
        memset(miss_seen, 0, (size_t)n_exp);
    }

    for (int i = 0; i < c * k_used; ++i) {
        const int eid  = ws->h_topk_ids[i];
        const int slot = ws->h_slots[i];
        if (eid < 0 || eid >= n_exp) continue;
        if (ws->h_pf_counts) ws->h_pf_counts[(size_t)phys * (size_t)n_exp + (size_t)eid]++;
        if (slot >= 0) {
            if (!ws->d_gate_ptrs[eid]) {
                void *d_gu = NULL, *d_dn = NULL;
                inkling2_expert_cache_slot_ptrs(ec, phys, slot, &d_gu, &d_dn);
                ws->d_gate_ptrs[eid] = d_gu;
                ws->d_down_ptrs[eid] = d_dn;
            }
        } else {
            if (!ws->h_gate_ptrs[eid]) {
                const void *h_gu = NULL, *h_dn = NULL;
                inkling2_expert_cache_host_ptrs(ec, phys, eid, &h_gu, &h_dn);
                ws->h_gate_ptrs[eid] = h_gu;
                ws->h_down_ptrs[eid] = h_dn;
            }
            if (n_exp <= (int)sizeof(miss_seen)) {
                if (!miss_seen[eid]) {
                    miss_seen[eid] = 1;
                    ws->h_miss_ids[n_uniq_miss++] = eid;
                }
            }
        }
    }
    // Ensure every expert entry in h_gate_ptrs / h_down_ptrs is valid if missed
    for (int e = 0; e < n_exp; ++e) {
        if (!ws->d_gate_ptrs[e] && !ws->h_gate_ptrs[e]) {
            const void *h_gu = NULL, *h_dn = NULL;
            inkling2_expert_cache_host_ptrs(ec, phys, e, &h_gu, &h_dn);
            ws->h_gate_ptrs[e] = h_gu;
            ws->h_down_ptrs[e] = h_dn;
        }
    }

    tuff_prefill_moe_layer_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.n_experts       = n_exp;
    desc.k_used          = k_used;
    desc.in_dim          = n_embd;
    desc.ffn_dim         = ffn_dim;
    desc.gu_type         = (int)L->ffn_gate_up_exps.info.type;
    desc.down_type       = (int)L->ffn_down_exps.info.type;
    desc.fused_gu        = 1;
    desc.gate_bytes      = L->ffn_gate_up_exps.info.size_bytes / (size_t)n_exp;
    desc.up_bytes        = 0;
    desc.down_bytes      = L->ffn_down_exps.info.size_bytes / (size_t)n_exp;
    desc.act_mode        = TUFF_MOE_ACT_SITU;
    desc.act_beta        = m->situ_beta;
    desc.act_linear_beta = m->situ_linear_beta;
    desc.d_gate          = ws->d_gate_ptrs;
    desc.d_up            = NULL;
    desc.d_down          = ws->d_down_ptrs;
    desc.h_gate          = ws->h_gate_ptrs;
    desc.h_up            = NULL;
    desc.h_down          = ws->h_down_ptrs;
    desc.h_scale_gu      = (const float *)L->ffn_gate_up_exps_scale.data;
    desc.h_scale_down    = (const float *)L->ffn_down_exps_scale.data;
    ink_prefill_d2d_cb_t d2d_cb = { ec, phys };
    desc.on_miss_staged  = ink_prefill_on_miss_staged;
    desc.on_miss_user    = &d2d_cb;

    // Clear h_gate_ptrs/h_down_ptrs pointers next layer since `phys` changes per layer
    int rc = tuff_prefill_moe_layer(
        ws->moe_ctx, &desc, c, ws->h_topk_ids, ws->h_topk_w, ws->d_norm_x, ws->d_moe_out, stream);
    memset((void *)ws->h_gate_ptrs, 0, (size_t)n_exp * sizeof(void *));
    memset((void *)ws->h_down_ptrs, 0, (size_t)n_exp * sizeof(void *));
    if (rc != 0) {
        cudaError_t ce = cudaGetLastError();
        fprintf(stderr, "[INKLING2] ERROR: tuff_prefill_moe_layer failed at phys_layer=%d (c=%d, cuda=%s)\n",
                phys, c, cudaGetErrorString(ce));
        abort();
    }

    // During chunked prefill, avoid admitting per-visit misses into the decode cache
    // because background H2D uploads on expert_cache->copy_stream contend with MoE streaming.

    // Post-MoE ShortConv + residual add
    inkling2_shortconv_step_f32_ncols(ws->d_moe_out, (const float *)L->ffn_post_conv.dev, NULL,
                                      f_conv_st, NULL, 0, ws->d_moe_out, n_embd, n_conv, 1, c);
    inkling2_add_vec_f32(ws->d_ffn_inp, ws->d_moe_out, ws->d_cur, c * n_embd);
}

int32_t inkling2_engine_prefill(inkling2_engine_t *eng, const int32_t *tokens, int n, int pos0) {
    if (!eng || !eng->model || !tokens || n < 1) return -1;
    const inkling2_model_t *m = eng->model;
    if (pos0 < 0 || pos0 + n > eng->max_context_len) {
        fprintf(stderr, "[INKLING2] ERROR: prefill positions [%d, %d) outside [0, %d)\n",
                pos0, pos0 + n, eng->max_context_len);
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= m->vocab_size) {
            fprintf(stderr, "[INKLING2] ERROR: token=%d outside [0, %u)\n", tokens[i], m->vocab_size);
            return -1;
        }
    }

    if (n < 16 || tuff_exact() || inkling2_q8_tc_enabled()) {
        int32_t last = -1;
        for (int i = 0; i < n; ++i) {
            last = inkling2_engine_forward_token(eng, tokens[i], pos0 + i);
            if (last < 0) return -1;
        }
        return last;
    }

    eng->last_batch_n = 0;
    const int dspark_on = inkling2_dspark_active();
    if (pos0 == 0 && dspark_on) {
        inkling2_dspark_reset();
    }

    int chunk_cap = 4096;
    const char *chunk_env = getenv("TUFF_PREFILL_CHUNK");
    const int has_env = (chunk_env && *chunk_env);
    if (has_env) {
        int v = atoi(chunk_env);
        if (v > 0) chunk_cap = v;
    }
    if (chunk_cap < 16) chunk_cap = 16;
    if (chunk_cap > 4096) chunk_cap = 4096;
    if (n < chunk_cap) chunk_cap = n;

    int pf_loan = 1;
    {
        const char *le = getenv("INKLING2_PF_LOAN");
        if (le && *le) pf_loan = atoi(le);
    }
    int did_loan = 0;

    inkling2_prefill_ws_t ws;
    int alloc_ok = 0;
    for (int try_cap = chunk_cap; try_cap >= 16; try_cap /= 2) {
        if (prefill_ws_alloc(&ws, m, try_cap, dspark_on) == 0) {
            chunk_cap = try_cap;
            alloc_ok = 1;
            break;
        }
        if (pf_loan && eng->expert_cache && !did_loan) {
            size_t free_b = 0, total_b = 0;
            (void)cudaMemGetInfo(&free_b, &total_b);
            size_t need_b = prefill_ws_bytes(m, try_cap, dspark_on);
            size_t shortfall = (need_b > free_b) ? (need_b - free_b) : (64ULL << 20);
            if (inkling2_expert_cache_release_bytes(eng->expert_cache, shortfall + (64ULL << 20)) > 0) {
                did_loan = 1;
                if (prefill_ws_alloc(&ws, m, try_cap, dspark_on) == 0) {
                    chunk_cap = try_cap;
                    alloc_ok = 1;
                    break;
                }
            }
        }
        if (try_cap == 16) break;
    }
    if (!alloc_ok) {
        fprintf(stderr, "[INKLING2] WARNING: prefill workspace allocation failed; falling back to token-by-token\n");
        int32_t last = -1;
        for (int i = 0; i < n; ++i) {
            last = inkling2_engine_forward_token(eng, tokens[i], pos0 + i);
            if (last < 0) return -1;
        }
        return last;
    }
    if (getenv("TUFF_TIMING") && getenv("TUFF_TIMING")[0] == '1') {
        fprintf(stderr, "[PREFILL] inkling2: n=%d chunk_cap=%d\n", n, chunk_cap);
    }

    cudaStream_t stream = eng->stream;
    inkling2_gpu_set_stream(stream);

    const int   n_embd = (int)m->embedding_length;
    const float eps    = m->rms_eps;
    const int   start  = (int)m->loop_start;
    const int   end    = (int)m->loop_end;
    const int   n_phys = (int)m->block_count;
    const uint32_t vocab_u = m->vocab_size_unpadded;

    int32_t best_token = -1;

    const char *prof_env = getenv("TUFF_PREFILL_PROF");
    const int prof_on = (prof_env && prof_env[0] == '1');
    double ip_mix = 0, ip_proj = 0, ip_attn = 0, ip_ffnmix = 0, ip_moe = 0, ip_t0 = 0;

    for (int p = 0; p < n; p += chunk_cap) {
        const int c = (n - p < chunk_cap) ? (n - p) : chunk_cap;
        if (inkling2_kv_ensure(eng, pos0 + p + c - 1) != 0) {
            prefill_ws_free(&ws);
            return -1;
        }
        if (prof_on) { cudaStreamSynchronize(stream); ip_t0 = ink2_prof_now(); }
        const int chunk_pos0 = pos0 + p;
        const int is_last_chunk = (p + c == n);

        *eng->h_pos = chunk_pos0;
        for (int t = 0; t < c; ++t) {
            const int pos = chunk_pos0 + t;
            ws.h_tau[t] = 1.0f + m->log_scale_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / (float)m->log_scale_floor));
        }
        CUDA_CHECK(cudaMemcpyAsync(ws.d_tau, ws.h_tau, (size_t)c * sizeof(float), cudaMemcpyHostToDevice, stream));

        // Token embeddings + tok_norm
        if (m->tok_embd.dev != NULL) {
            for (int t = 0; t < c; ++t) {
                inkling2_embed_q8_0_f32(m->tok_embd.dev, tokens[p + t], ws.d_cur + (size_t)t * n_embd, n_embd);
            }
        } else {
            for (int t = 0; t < c; ++t) {
                const block_q8_0 *emb_row = (const block_q8_0 *)m->tok_embd.data + (size_t)tokens[p + t] * (n_embd / QK8_0);
                dequant_q8_0_row_f32(emb_row, ws.h_embd + (size_t)t * n_embd, n_embd);
            }
            CUDA_CHECK(cudaMemcpyAsync(ws.d_cur, ws.h_embd, (size_t)c * n_embd * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
        }
        inkling2_rmsnorm_f32(ws.d_cur, (const float *)m->tok_norm.dev, ws.d_cur, n_embd, c, eps);

        int n_blocks = 0;
        int visit    = 0;

        // Prelude (visits 0..5)
        for (int il = 0; il < start; ++il) {
            run_prefill_layer(eng, &ws, visit++, il, il, &n_blocks, 0, NULL, c, dspark_on);
        }

        CUDA_CHECK(cudaMemcpyAsync(ws.d_prelude, ws.d_cur, (size_t)c * n_embd * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        const int prelude_n_blocks = n_blocks;

        // Looped core passes
        int n_bank = 0;
        for (uint32_t pass = 0; pass < m->loop_count; ++pass) {
            if (pass > 0) {
                const int bank_start = prelude_n_blocks + 1;
                n_bank = n_blocks - bank_start;
                if (n_bank < 0) n_bank = 0;
                if (n_bank > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(ws.d_bank,
                                               ws.d_blocks + (size_t)bank_start * c * n_embd,
                                               (size_t)n_bank * c * n_embd * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream));
                }
                CUDA_CHECK(cudaMemcpyAsync(ws.d_bank_out, ws.d_cur, (size_t)c * n_embd * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(ws.d_cur, ws.d_prelude, (size_t)c * n_embd * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                n_blocks = prelude_n_blocks;
            }
            for (int ip = start; ip < end; ++ip) {
                const int il = (pass == 0) ? ip : (n_phys + (int)(pass - 1) * (end - start) + (ip - start));
                const inkling2_loop_layer_t *loop = (pass == 0) ? NULL : &m->loop_layers[ip - start];
                run_prefill_layer(eng, &ws, visit++, il, ip, &n_blocks, n_bank, loop, c, dspark_on);
            }
        }

        // Postlude
        for (int il = end; il < n_phys; ++il) {
            run_prefill_layer(eng, &ws, visit++, il, il, &n_blocks, 0, NULL, c, dspark_on);
        }

        if (dspark_on) {
            const float *nw[1] = { (const float *)m->output_norm.dev };
            float       *no[1] = { ws.d_norm_x };
            run_prefill_mix_fused(m, ws.d_blocks, n_blocks, ws.d_cur, NULL, NULL,
                                  (const float *)m->output_res_query.dev, nw, no, 1, c);
            CUDA_CHECK(cudaMemcpyAsync(ws.d_taps + (size_t)3 * c * n_embd, ws.d_norm_x,
                                       (size_t)c * n_embd * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            for (int t = 0; t < c; ++t) {
                for (int tap = 0; tap < 4; ++tap) {
                    inkling2_dspark_tap_single(tap, ws.d_taps + ((size_t)tap * c + t) * n_embd, stream);
                }
                inkling2_dspark_commit_single(chunk_pos0 + t, stream);
            }
        }

        inkling2_expert_cache_step_kept(eng->expert_cache, c);
        if (prof_on) {
            cudaStreamSynchronize(stream);
            fprintf(stderr, "[INK2-PROF] chunk c=%d wall=%.3fs\n", c, ink2_prof_now() - ip_t0);
        }
        (void)ip_mix; (void)ip_proj; (void)ip_attn; (void)ip_ffnmix; (void)ip_moe;

        if (is_last_chunk) {
            if (dspark_on) {
                CUDA_CHECK(cudaMemcpyAsync(eng->d_norm_x, ws.d_norm_x + (size_t)(c - 1) * n_embd,
                                           (size_t)n_embd * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                inkling2_quantize_q8_1(eng->d_norm_x, eng->d_xq8, n_embd);
            } else {
                const float *ptrs_last[INKLING2_MAX_BLOCKS_HIST + 1];
                for (int i = 0; i < n_blocks; ++i) {
                    ptrs_last[i] = ws.d_blocks + ((size_t)i * c + (size_t)(c - 1)) * n_embd;
                }
                ptrs_last[n_blocks] = ws.d_cur + (size_t)(c - 1) * n_embd;
                const float *nw[1] = { (const float *)m->output_norm.dev };
                float       *no[1] = { eng->d_norm_x };
                inkling2_mix_rmsnorm_q8_1_f32(
                    ptrs_last, n_blocks + 1, NULL, NULL, NULL,
                    (const float *)m->output_res_query.dev, nw, no, eng->d_xq8,
                    n_embd, 1, eps);
            }

            inkling2_mat_vec_q8_0_q8_1(m->output.dev, eng->d_xq8, eng->d_logits, n_embd, (int)vocab_u);
            inkling2_logit_softcap_argmax_f32(eng->d_logits, eng->d_block_max, eng->d_block_idx, eng->d_best_token,
                                              (int)vocab_u, m->final_logit_softcapping);

            if (eng->sampler_params.temp > 0.0f) {
                CUDA_CHECK(cudaMemcpyAsync(eng->h_logits, eng->d_logits,
                                           (size_t)vocab_u * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                best_token = sampler_sample(&eng->sampler, eng->h_logits, (int32_t)vocab_u);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(eng->h_best, eng->d_best_token, sizeof(int),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                best_token = *eng->h_best;
                sampler_accept_token(&eng->sampler, best_token);
            }
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    int *pf_counts_copy = NULL;
    if (did_loan && eng->expert_cache && ws.h_pf_counts) {
        size_t cnt_bytes = (size_t)m->block_count * (size_t)m->expert_count * sizeof(int);
        pf_counts_copy = (int *)malloc(cnt_bytes);
        if (pf_counts_copy) memcpy(pf_counts_copy, ws.h_pf_counts, cnt_bytes);
    }
    prefill_ws_free(&ws);
    if (did_loan && eng->expert_cache) {
        inkling2_expert_cache_regrow(eng->expert_cache);
        if (pf_counts_copy) {
            const int n_exp = (int)m->expert_count;
            for (int l = 0; l < n_phys; ++l) {
                inkling2_expert_cache_prefill_replan(
                    eng->expert_cache, l, pf_counts_copy + (size_t)l * n_exp, n_exp, 64);
            }
            free(pf_counts_copy);
        }
    }
    {
        static int debug_shrink_done = 0;
        const char *ds = getenv("INKLING2_DEBUG_SHRINK");
        if (!debug_shrink_done && ds && atoi(ds) > 0 && eng->expert_cache) {
            debug_shrink_done = 1;
            size_t req = (size_t)atoi(ds) << 20;
            inkling2_expert_cache_release_bytes(eng->expert_cache, req);
            inkling2_expert_cache_regrow(eng->expert_cache);
        }
    }
    return best_token;
}

// -----------------------------------------------------------------------------
// VTable adapter functions
// -----------------------------------------------------------------------------
static void* vt_inkling2_model_load(const char *path) {
    return inkling2_model_load(path);
}

static void vt_inkling2_model_free(void *model) {
    inkling2_model_free((inkling2_model_t *)model);
}

static void vt_inkling2_model_print_inspection(const void *model) {
    inkling2_model_print_inspection((const inkling2_model_t *)model);
}

static gguf_context_t* vt_inkling2_model_get_gguf(void *model) {
    return ((inkling2_model_t *)model)->gguf;
}

static int32_t vt_inkling2_model_get_bos(void *model) {
    return ((const inkling2_model_t *)model)->bos_token_id;
}

static int32_t vt_inkling2_model_get_eos(void *model) {
    return ((const inkling2_model_t *)model)->eos_token_id;
}

static uint32_t vt_inkling2_model_get_vocab_size(void *model) {
    return ((const inkling2_model_t *)model)->vocab_size_unpadded;
}

static int vt_inkling2_gpu_prepare(void *model, int *max_context_len, int fill_ram) {
    return inkling2_gpu_prepare((inkling2_model_t *)model, max_context_len, fill_ram);
}

static void vt_inkling2_gpu_shutdown(void *model) {
    inkling2_gpu_shutdown((inkling2_model_t *)model);
}

static void* vt_inkling2_engine_init(void *model, int max_context_len) {
    return inkling2_engine_init((inkling2_model_t *)model, max_context_len);
}

static void vt_inkling2_engine_free(void *engine) {
    inkling2_engine_free((inkling2_engine_t *)engine);
}

static void vt_inkling2_engine_set_sampler(void *engine, const sampler_params_t *params) {
    inkling2_engine_set_sampler((inkling2_engine_t *)engine, params);
}

static void vt_inkling2_engine_reset(void *engine) {
    inkling2_engine_reset_context((inkling2_engine_t *)engine);
}

static int32_t vt_inkling2_engine_forward_token(void *engine, int32_t token, int pos) {
    return inkling2_engine_forward_token((inkling2_engine_t *)engine, token, pos);
}

static int vt_inkling2_engine_forward_batch(
        void          *engine,
        const int32_t *tokens,
        int            n,
        int            pos0,
        int32_t       *argmax_out,
        float         *logits_out) {
    return inkling2_engine_forward_batch((inkling2_engine_t *)engine, tokens, n, pos0, argmax_out, logits_out);
}

static int vt_inkling2_engine_rollback(void *engine, int n_keep) {
    return inkling2_engine_rollback((inkling2_engine_t *)engine, n_keep);
}

static int32_t vt_inkling2_engine_prefill(void *engine, const int32_t *tokens, int n, int pos0) {
    return inkling2_engine_prefill((inkling2_engine_t *)engine, tokens, n, pos0);
}

const engine_vtable_t inkling2_engine_vtable = {
    .arch                   = TUFF_ARCH_INKLING2_LOOP,
    .name                   = "inkling2",
    .model_load             = vt_inkling2_model_load,
    .model_free             = vt_inkling2_model_free,
    .model_print_inspection = vt_inkling2_model_print_inspection,
    .model_get_gguf         = vt_inkling2_model_get_gguf,
    .model_get_bos          = vt_inkling2_model_get_bos,
    .model_get_eos          = vt_inkling2_model_get_eos,
    .model_get_vocab_size   = vt_inkling2_model_get_vocab_size,
    .gpu_prepare            = vt_inkling2_gpu_prepare,
    .gpu_shutdown           = vt_inkling2_gpu_shutdown,
    .engine_init            = vt_inkling2_engine_init,
    .engine_free            = vt_inkling2_engine_free,
    .engine_set_sampler     = vt_inkling2_engine_set_sampler,
    .engine_reset           = vt_inkling2_engine_reset,
    .engine_forward_token   = vt_inkling2_engine_forward_token,
    .engine_forward_batch   = vt_inkling2_engine_forward_batch,
    .engine_rollback        = vt_inkling2_engine_rollback,
    .engine_prefill         = vt_inkling2_engine_prefill,
};
