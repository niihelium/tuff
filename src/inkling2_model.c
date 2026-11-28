#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "inkling2_model.h"
#include "inkling2_gpu.h"
#include "cuda_check.h"
#include <cuda_runtime.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>

static void advise_gguf_thp(const gguf_context_t *gguf) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (!gguf || !gguf->mmap_addr || gguf->file_size == 0) return;
    const char *no_thp = getenv("INKLING2_NO_THP");
    if (no_thp && *no_thp && strcmp(no_thp, "0") != 0) return;

    const uintptr_t hp_align = (uintptr_t)2u << 20; // 2 MiB
    const uintptr_t raw_beg = (uintptr_t)gguf->mmap_addr;
    const uintptr_t raw_end = raw_beg + (uintptr_t)gguf->file_size;
    if (raw_end <= raw_beg) return;

    // Align inward to 2 MiB so VM_HUGEPAGE never straddles partial boundary pages.
    const uintptr_t aligned_beg = (raw_beg + hp_align - 1u) & ~(hp_align - 1u);
    const uintptr_t aligned_end = raw_end & ~(hp_align - 1u);
    if (aligned_end > aligned_beg && (aligned_end - aligned_beg) >= hp_align) {
        void *aligned_ptr = (void *)aligned_beg;
        size_t aligned_len = (size_t)(aligned_end - aligned_beg);
        if (madvise(aligned_ptr, aligned_len, MADV_HUGEPAGE) != 0) {
            if (errno != EINVAL && errno != ENOTSUP) {
                fprintf(stderr, "[Inkling2] madvise(MADV_HUGEPAGE, %zu MiB) skipped: %s\n",
                        aligned_len >> 20, strerror(errno));
            }
        }
    }
#else
    (void)gguf;
#endif
}

static uint32_t kv_elem_u32(uint32_t item_type, const void *data, uint64_t idx, bool *ok) {
    *ok = true;
    switch (item_type) {
        case GGUF_TYPE_UINT32: return ((const uint32_t *)data)[idx];
        case GGUF_TYPE_INT32:  return (uint32_t)((const int32_t *)data)[idx];
        case GGUF_TYPE_UINT64: return (uint32_t)((const uint64_t *)data)[idx];
        case GGUF_TYPE_INT64:  return (uint32_t)((const int64_t *)data)[idx];
        case GGUF_TYPE_UINT16: return (uint32_t)((const uint16_t *)data)[idx];
        case GGUF_TYPE_INT16:  return (uint32_t)((const int16_t *)data)[idx];
        case GGUF_TYPE_UINT8:  return (uint32_t)((const uint8_t *)data)[idx];
        case GGUF_TYPE_INT8:   return (uint32_t)((const int8_t *)data)[idx];
        default:
            *ok = false;
            return 0;
    }
}

static uint32_t get_u32_or_arr(const gguf_context_t *gguf, const char *key,
                               uint32_t default_val, uint32_t expected_len, bool *all_equal) {
    if (all_equal) *all_equal = true;
    const gguf_kv_t *kv = tuff_gguf_get_kv(gguf, key);
    if (!kv) return default_val;

    switch (kv->type) {
        case GGUF_TYPE_UINT32: return kv->val.u32;
        case GGUF_TYPE_INT32:  return (uint32_t)kv->val.i32;
        case GGUF_TYPE_UINT64: return (uint32_t)kv->val.u64;
        case GGUF_TYPE_INT64:  return (uint32_t)kv->val.i64;
        case GGUF_TYPE_ARRAY: {
            if (!kv->val.arr.data || kv->val.arr.len == 0) return default_val;
            bool ok = false;
            uint32_t v0 = kv_elem_u32(kv->val.arr.item_type, kv->val.arr.data, 0, &ok);
            if (!ok) return default_val;
            if (all_equal && expected_len > 0) {
                uint64_t n = kv->val.arr.len < expected_len ? kv->val.arr.len : expected_len;
                for (uint64_t i = 1; i < n; ++i) {
                    uint32_t vi = kv_elem_u32(kv->val.arr.item_type, kv->val.arr.data, i, &ok);
                    if (!ok || vi != v0) {
                        *all_equal = false;
                        break;
                    }
                }
            }
            return v0;
        }
        default:
            return default_val;
    }
}

static int32_t get_i32(const gguf_context_t *gguf, const char *key, int32_t default_val) {
    const gguf_kv_t *kv = tuff_gguf_get_kv(gguf, key);
    if (!kv) return default_val;
    switch (kv->type) {
        case GGUF_TYPE_INT32:  return kv->val.i32;
        case GGUF_TYPE_UINT32: return (int32_t)kv->val.u32;
        case GGUF_TYPE_INT64:  return (int32_t)kv->val.i64;
        case GGUF_TYPE_UINT64: return (int32_t)kv->val.u64;
        default:               return default_val;
    }
}

static bool bind_tensor(const gguf_context_t *gguf, inkling2_tensor_t *t, const char *name, bool required) {
    const gguf_tensor_info_t *info = tuff_gguf_get_tensor(gguf, name);
    if (!info) {
        if (required) {
            fprintf(stderr, "[Inkling2] ERROR: Required tensor '%s' missing from GGUF file\n", name);
        }
        memset(t, 0, sizeof(*t));
        return false;
    }
    if (info->size_bytes == 0) {
        fprintf(stderr, "[Inkling2] ERROR: Tensor '%s' has unsupported ggml type %u (size_bytes=0)\n",
                name, info->type);
        memset(t, 0, sizeof(*t));
        return false;
    }
    t->info = *info;
    t->data = gguf->tensor_data_blob + info->offset;
    t->dev  = NULL;
    return true;
}

int inkling2_model_is_arch(const char *gguf_filepath) {
    gguf_context_t *gguf = tuff_gguf_parse_file(gguf_filepath);
    if (!gguf) return 0;

    const gguf_kv_t *kv = tuff_gguf_get_kv(gguf, "general.architecture");
    int match = (kv && kv->type == GGUF_TYPE_STRING && strcmp(kv->val.str, "inkling2_loop") == 0) ? 1 : 0;
    tuff_gguf_free(gguf);
    return match;
}

inkling2_model_t* inkling2_model_load(const char *gguf_filepath) {
    gguf_context_t *gguf = tuff_gguf_parse_file(gguf_filepath);
    if (!gguf) return NULL;

    const gguf_kv_t *arch_kv = tuff_gguf_get_kv(gguf, "general.architecture");
    if (!arch_kv || arch_kv->type != GGUF_TYPE_STRING || strcmp(arch_kv->val.str, "inkling2_loop") != 0) {
        fprintf(stderr, "[Inkling2] ERROR: GGUF architecture is not 'inkling2_loop'\n");
        tuff_gguf_free(gguf);
        return NULL;
    }

    inkling2_model_t *m = (inkling2_model_t *)calloc(1, sizeof(inkling2_model_t));
    if (!m) {
        tuff_gguf_free(gguf);
        return NULL;
    }
    m->gguf = gguf;

    m->block_count         = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.block_count", 24);
    m->embedding_length    = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.embedding_length", 2304);
    m->context_length      = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.context_length", 1048576);
    m->vocab_size          = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.vocab_size", 0);
    m->vocab_size_unpadded = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.vocab_size_unpadded", 0);

    if (m->block_count == 0 || m->block_count > INKLING2_MAX_LAYERS) {
        fprintf(stderr, "[Inkling2] ERROR: block_count=%u out of supported range [1, %d]\n",
                m->block_count, INKLING2_MAX_LAYERS);
        inkling2_model_free(m);
        return NULL;
    }

    bool heads_eq = true, kv_heads_eq = true, exp_ffn_eq = true;
    m->head_count    = get_u32_or_arr(gguf, "inkling2_loop.attention.head_count", 24, m->block_count, &heads_eq);
    m->head_count_kv = get_u32_or_arr(gguf, "inkling2_loop.attention.head_count_kv", 8, m->block_count, &kv_heads_eq);
    if (!heads_eq || !kv_heads_eq) {
        fprintf(stderr, "[Inkling2] ERROR: non-uniform per-layer head_count / head_count_kv is not supported\n");
        inkling2_model_free(m);
        return NULL;
    }

    uint32_t default_hd = m->head_count ? (m->embedding_length / m->head_count) : 128;
    m->head_dim       = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.attention.key_length", default_hd);
    m->sliding_window = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.attention.sliding_window", 1024);

    // Parse attention.sliding_window_pattern (bool array)
    {
        const gguf_kv_t *pat = tuff_gguf_get_kv(gguf, "inkling2_loop.attention.sliding_window_pattern");
        if (!pat || pat->type != GGUF_TYPE_ARRAY || !pat->val.arr.data || pat->val.arr.len < m->block_count) {
            fprintf(stderr, "[Inkling2] ERROR: missing or invalid inkling2_loop.attention.sliding_window_pattern\n");
            inkling2_model_free(m);
            return NULL;
        }
        if (pat->val.arr.item_type == GGUF_TYPE_BOOL ||
            pat->val.arr.item_type == GGUF_TYPE_UINT8 ||
            pat->val.arr.item_type == GGUF_TYPE_INT8) {
            const uint8_t *arr = (const uint8_t *)pat->val.arr.data;
            for (uint32_t i = 0; i < m->block_count; ++i) {
                m->layers[i].is_swa = (arr[i] != 0);
            }
        } else if (pat->val.arr.item_type == GGUF_TYPE_UINT32 ||
                   pat->val.arr.item_type == GGUF_TYPE_INT32) {
            const uint32_t *arr = (const uint32_t *)pat->val.arr.data;
            for (uint32_t i = 0; i < m->block_count; ++i) {
                m->layers[i].is_swa = (arr[i] != 0);
            }
        } else {
            fprintf(stderr, "[Inkling2] ERROR: unsupported sliding_window_pattern element type %u\n",
                    pat->val.arr.item_type);
            inkling2_model_free(m);
            return NULL;
        }
    }

    m->relative_length = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.attention.relative_length", 16);
    m->relative_extent = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.attention.relative_extent", 1024);
    m->relative_clip   = tuff_gguf_get_kv_f32(gguf, "inkling2_loop.attention.relative_clip", 8.0f);
    m->qk_clip         = tuff_gguf_get_kv_f32(gguf, "inkling2_loop.attention.qk_clip", 22.627417f);
    m->log_scale_floor = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.attention.log_scale_floor", 8192);
    m->log_scale_alpha = tuff_gguf_get_kv_f32(gguf, "inkling2_loop.attention.log_scale_alpha", 0.1f);
    m->rms_eps         = tuff_gguf_get_kv_f32(gguf, "inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);

    m->attn_res_block_size = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.attn_res.block_size", 6);
    m->shortconv_l_cache   = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.shortconv.l_cache", 4);
    m->sconv_channels      = 2u * m->head_count_kv * m->head_dim + 2u * m->embedding_length;

    m->expert_count         = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.expert_count", 128);
    m->expert_used_count    = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.expert_used_count", 8);
    m->expert_ffn_length    = get_u32_or_arr(gguf, "inkling2_loop.expert_feed_forward_length", 1152, m->block_count, &exp_ffn_eq);
    if (!exp_ffn_eq) {
        fprintf(stderr, "[Inkling2] ERROR: non-uniform per-layer expert_feed_forward_length is not supported\n");
        inkling2_model_free(m);
        return NULL;
    }
    m->expert_weights_scale    = tuff_gguf_get_kv_f32(gguf, "inkling2_loop.expert_weights_scale", 8.0f);
    m->situ_beta               = tuff_gguf_get_kv_f32(gguf, "inkling2_loop.activation.situ_beta", 4.0f);
    m->situ_linear_beta        = tuff_gguf_get_kv_f32(gguf, "inkling2_loop.activation.situ_linear_beta", 25.0f);
    m->final_logit_softcapping = tuff_gguf_get_kv_f32(gguf, "inkling2_loop.final_logit_softcapping", 0.0f);

    m->loop_start     = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.loop.start", 6);
    m->loop_end       = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.loop.end", 18);
    m->loop_count     = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.loop.count", 3);
    m->loop_gate_rank = tuff_gguf_get_kv_u32(gguf, "inkling2_loop.loop.gate_rank", 64);

    if (m->loop_start >= m->loop_end || m->loop_end > m->block_count || m->loop_count == 0) {
        fprintf(stderr, "[Inkling2] ERROR: invalid loop range [%u, %u) count=%u for %u layers\n",
                m->loop_start, m->loop_end, m->loop_count, m->block_count);
        inkling2_model_free(m);
        return NULL;
    }
    uint32_t core_len = m->loop_end - m->loop_start;
    if (core_len > INKLING2_MAX_CORE) {
        fprintf(stderr, "[Inkling2] ERROR: loop core length %u exceeds INKLING2_MAX_CORE=%d\n",
                core_len, INKLING2_MAX_CORE);
        inkling2_model_free(m);
        return NULL;
    }
    m->n_slots = m->block_count + (m->loop_count - 1u) * core_len;
    if (m->n_slots > INKLING2_MAX_SLOTS) {
        fprintf(stderr, "[Inkling2] ERROR: n_slots=%u exceeds INKLING2_MAX_SLOTS=%d\n",
                m->n_slots, INKLING2_MAX_SLOTS);
        inkling2_model_free(m);
        return NULL;
    }

    m->bos_token_id = get_i32(gguf, "tokenizer.ggml.bos_token_id", -1);
    m->eos_token_id = get_i32(gguf, "tokenizer.ggml.eos_token_id", -1);

    // Bind global tensors
    if (!bind_tensor(gguf, &m->tok_embd,         "token_embd.weight",       true) ||
        !bind_tensor(gguf, &m->tok_norm,         "token_embd_norm.weight",  true) ||
        !bind_tensor(gguf, &m->output,           "output.weight",           true) ||
        !bind_tensor(gguf, &m->output_norm,      "output_norm.weight",      true) ||
        !bind_tensor(gguf, &m->output_res_query, "output_res_query.weight", true)) {
        inkling2_model_free(m);
        return NULL;
    }

    if (m->vocab_size == 0) {
        m->vocab_size = (uint32_t)m->tok_embd.info.dims[1];
    }
    if (m->vocab_size_unpadded == 0) {
        m->vocab_size_unpadded = m->vocab_size;
    }

    // Bind per-layer tensors
    char tname[128];
    for (uint32_t i = 0; i < m->block_count; ++i) {
        inkling2_layer_t *L = &m->layers[i];
        bool ok = true;

        snprintf(tname, sizeof(tname), "blk.%u.attn_q.weight", i);         ok &= bind_tensor(gguf, &L->wq, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_k.weight", i);         ok &= bind_tensor(gguf, &L->wk, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_v.weight", i);         ok &= bind_tensor(gguf, &L->wv, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_output.weight", i);    ok &= bind_tensor(gguf, &L->wo, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_gate.weight", i);      ok &= bind_tensor(gguf, &L->wqkv_gate, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_q_clip.weight", i);    ok &= bind_tensor(gguf, &L->attn_q_clip, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_sink_proj.weight", i); ok &= bind_tensor(gguf, &L->attn_sink_proj, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_rel.weight", i);       ok &= bind_tensor(gguf, &L->attn_rel, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_rel_bias.weight", i);  ok &= bind_tensor(gguf, &L->attn_rel_bias, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_rel_clip.weight", i);  ok &= bind_tensor(gguf, &L->attn_rel_clip, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_k_conv.weight", i);    ok &= bind_tensor(gguf, &L->attn_k_conv, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_v_conv.weight", i);    ok &= bind_tensor(gguf, &L->attn_v_conv, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.attn_post_conv.weight", i); ok &= bind_tensor(gguf, &L->attn_post_conv, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_post_conv.weight", i);  ok &= bind_tensor(gguf, &L->ffn_post_conv, tname, true);

        if (L->is_swa) {
            snprintf(tname, sizeof(tname), "blk.%u.attn_norm.weight", i);
            ok &= bind_tensor(gguf, &L->attn_norm, tname, true);
        } else {
            snprintf(tname, sizeof(tname), "blk.%u.attn_q_inp_norm.weight", i);  ok &= bind_tensor(gguf, &L->attn_q_inp_norm, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.attn_k_inp_norm.weight", i);  ok &= bind_tensor(gguf, &L->attn_k_inp_norm, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.attn_v_inp_norm.weight", i);  ok &= bind_tensor(gguf, &L->attn_v_inp_norm, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.attn_k_conv_proj.weight", i); ok &= bind_tensor(gguf, &L->attn_k_conv_proj, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.attn_v_conv_proj.weight", i); ok &= bind_tensor(gguf, &L->attn_v_conv_proj, tname, true);
        }

        if (i > 0) {
            snprintf(tname, sizeof(tname), "blk.%u.attn_res_query.weight", i);
            ok &= bind_tensor(gguf, &L->attn_res_query, tname, true);
        }
        snprintf(tname, sizeof(tname), "blk.%u.ffn_res_query.weight", i); ok &= bind_tensor(gguf, &L->ffn_res_query, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_norm.weight", i);      ok &= bind_tensor(gguf, &L->ffn_norm, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_inp.weight", i);  ok &= bind_tensor(gguf, &L->ffn_gate_inp, tname, true);

        // Mainline GGUF uses blk.%u.exp_probs_b.bias (LLM_TENSOR_FFN_EXP_PROBS_B); check ffn_exp_probs_b.bias as fallback.
        snprintf(tname, sizeof(tname), "blk.%u.exp_probs_b.bias", i);
        if (!bind_tensor(gguf, &L->ffn_exp_probs_b, tname, false)) {
            snprintf(tname, sizeof(tname), "blk.%u.ffn_exp_probs_b.bias", i);
            bind_tensor(gguf, &L->ffn_exp_probs_b, tname, false);
        }

        snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_up_exps.weight", i); ok &= bind_tensor(gguf, &L->ffn_gate_up_exps, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_down_exps.weight", i);    ok &= bind_tensor(gguf, &L->ffn_down_exps, tname, true);

        snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_up_exps.scale", i);
        bind_tensor(gguf, &L->ffn_gate_up_exps_scale, tname, false);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_down_exps.scale", i);
        bind_tensor(gguf, &L->ffn_down_exps_scale, tname, false);

        if (!ok) {
            inkling2_model_free(m);
            return NULL;
        }
    }

    // Bind loop controller tensors for layers [loop_start, loop_end)
    static const char *ctrl_names[INKLING2_LOOP_CTRL_COUNT] = { "q", "k", "v", "ffn" };
    for (uint32_t i = m->loop_start; i < m->loop_end; ++i) {
        inkling2_loop_layer_t *LL = &m->loop_layers[i - m->loop_start];
        bool ok = true;

        snprintf(tname, sizeof(tname), "blk.%u.loop_msg_query.weight", i);
        ok &= bind_tensor(gguf, &LL->msg_query, tname, true);

        for (int c = 0; c < INKLING2_LOOP_CTRL_COUNT; ++c) {
            snprintf(tname, sizeof(tname), "blk.%u.loop_%s_ctrl_down.weight", i, ctrl_names[c]);
            ok &= bind_tensor(gguf, &LL->ctrl_down[c], tname, true);

            snprintf(tname, sizeof(tname), "blk.%u.loop_%s_ctrl_gain.weight", i, ctrl_names[c]);
            ok &= bind_tensor(gguf, &LL->ctrl_gain[c], tname, true);

            snprintf(tname, sizeof(tname), "blk.%u.loop_%s_ctrl_forget.weight", i, ctrl_names[c]);
            ok &= bind_tensor(gguf, &LL->ctrl_forget[c], tname, true);
        }

        if (!ok) {
            inkling2_model_free(m);
            return NULL;
        }
    }

    advise_gguf_thp(m->gguf);

    return m;
}

void inkling2_model_free(inkling2_model_t *model) {
    if (!model) return;
    if (model->gpu_prepared) {
        inkling2_gpu_shutdown(model);
    }
    if (model->gguf) {
        tuff_gguf_free(model->gguf);
    }
    free(model);
}

void inkling2_model_print_inspection(const inkling2_model_t *model) {
    if (!model) return;
    uint32_t n_swa = 0, n_global = 0, n_nvfp4 = 0, n_q8 = 0;
    size_t dense_bytes = model->tok_norm.info.size_bytes +
                         model->output.info.size_bytes +
                         model->output_norm.info.size_bytes +
                         model->output_res_query.info.size_bytes;
    size_t expert_bytes = 0;

    for (uint32_t i = 0; i < model->block_count; ++i) {
        const inkling2_layer_t *L = &model->layers[i];
        if (L->is_swa) n_swa++; else n_global++;
        if (L->ffn_gate_up_exps.info.type == GGML_TYPE_NVFP4) n_nvfp4++;
        else if (L->ffn_gate_up_exps.info.type == GGML_TYPE_Q8_0) n_q8++;

        dense_bytes += L->wq.info.size_bytes + L->wk.info.size_bytes + L->wv.info.size_bytes +
                       L->wo.info.size_bytes + L->wqkv_gate.info.size_bytes +
                       L->attn_q_clip.info.size_bytes + L->attn_sink_proj.info.size_bytes +
                       L->attn_rel.info.size_bytes + L->attn_rel_bias.info.size_bytes + L->attn_rel_clip.info.size_bytes +
                       L->attn_k_conv.info.size_bytes + L->attn_v_conv.info.size_bytes +
                       L->attn_post_conv.info.size_bytes + L->ffn_post_conv.info.size_bytes +
                       L->attn_norm.info.size_bytes + L->attn_q_inp_norm.info.size_bytes +
                       L->attn_k_inp_norm.info.size_bytes + L->attn_v_inp_norm.info.size_bytes +
                       L->attn_k_conv_proj.info.size_bytes + L->attn_v_conv_proj.info.size_bytes +
                       L->attn_res_query.info.size_bytes + L->ffn_res_query.info.size_bytes +
                       L->ffn_norm.info.size_bytes + L->ffn_gate_inp.info.size_bytes +
                       L->ffn_exp_probs_b.info.size_bytes +
                       L->ffn_gate_up_exps_scale.info.size_bytes + L->ffn_down_exps_scale.info.size_bytes;
        expert_bytes += L->ffn_gate_up_exps.info.size_bytes + L->ffn_down_exps.info.size_bytes;
    }

    uint32_t core_len = model->loop_end - model->loop_start;
    for (uint32_t k = 0; k < core_len; ++k) {
        const inkling2_loop_layer_t *LL = &model->loop_layers[k];
        dense_bytes += LL->msg_query.info.size_bytes;
        for (int c = 0; c < INKLING2_LOOP_CTRL_COUNT; ++c) {
            dense_bytes += LL->ctrl_down[c].info.size_bytes +
                           LL->ctrl_gain[c].info.size_bytes +
                           LL->ctrl_forget[c].info.size_bytes;
        }
    }

    printf("==================================================================\n");
    printf("                  INKLING 2 MODEL INSPECTION                      \n");
    printf("==================================================================\n");
    printf("  Architecture:         inkling2_loop\n");
    printf("  Physical Layers:      %u (%u SWA, %u global)\n", model->block_count, n_swa, n_global);
    printf("  Loop Core:            layers [%u, %u) x %u passes (gate_rank=%u, %u slots)\n",
           model->loop_start, model->loop_end, model->loop_count, model->loop_gate_rank, model->n_slots);
    printf("  Embedding Dimension:  %u (RMS eps=%.1e)\n", model->embedding_length, model->rms_eps);
    printf("  Context Length:       %u (SWA window=%u)\n", model->context_length, model->sliding_window);
    printf("  Vocabulary Size:      %u padded / %u unpadded (BOS=%d, EOS=%d)\n",
           model->vocab_size, model->vocab_size_unpadded, model->bos_token_id, model->eos_token_id);
    printf("  Attention Heads:      %u Q, %u KV (dim %u)\n", model->head_count, model->head_count_kv, model->head_dim);
    printf("  RelPos / Clip / Log:  rel_len=%u, extent=%u, rel_clip=%.2f, qk_clip=%.4f, log_floor=%u (alpha=%.2f)\n",
           model->relative_length, model->relative_extent, model->relative_clip,
           model->qk_clip, model->log_scale_floor, model->log_scale_alpha);
    printf("  AttnRes / ShortConv:  block_size=%u, l_cache=%u, sconv_channels=%u\n",
           model->attn_res_block_size, model->shortconv_l_cache, model->sconv_channels);
    printf("  MoE Configuration:    %u experts, top-%u, ffn_dim=%u, scale=%.2f (%u NVFP4, %u Q8_0 layers)\n",
           model->expert_count, model->expert_used_count, model->expert_ffn_length,
           model->expert_weights_scale, n_nvfp4, n_q8);
    printf("  Activations / Head:   situ_beta=%.2f, situ_linear_beta=%.2f, final_logit_softcap=%.2f\n",
           model->situ_beta, model->situ_linear_beta, model->final_logit_softcapping);
    printf("  Weight Footprint:     %.2f MiB dense (VRAM), %.2f MiB tok_embd (host-resident), %.2f MiB experts (host-resident)\n",
           (double)dense_bytes / (1024.0 * 1024.0),
           (double)model->tok_embd.info.size_bytes / (1024.0 * 1024.0),
           (double)expert_bytes / (1024.0 * 1024.0));
    printf("==================================================================\n");
}

static void upload_tensor(inkling2_tensor_t *t, size_t *vram_bytes) {
    if (!t || !t->data || t->info.size_bytes == 0) return;
    if (t->dev) return;
    CUDA_CHECK(cudaMalloc(&t->dev, t->info.size_bytes));
    CUDA_CHECK(cudaMemcpy(t->dev, t->data, t->info.size_bytes, cudaMemcpyHostToDevice));
    if (vram_bytes) *vram_bytes += t->info.size_bytes;
}

static void upload_q8_dense_tensor(inkling2_tensor_t *t, size_t *vram_bytes) {
    if (!t || !t->data || t->info.size_bytes == 0) return;
    if (t->dev) return;
    if (t->info.type == GGML_TYPE_Q8_0 &&
        t->info.n_dims == 2 &&
        t->info.dims[0] > 0 && (t->info.dims[0] % QK8_0) == 0 &&
        t->info.dims[1] >= 16) {
        inkling2_q8_0_upload_dense(
            t->data, t->info.size_bytes,
            (int)t->info.dims[0], (int)t->info.dims[1], &t->dev);
        if (vram_bytes) *vram_bytes += t->info.size_bytes;
        return;
    }
    upload_tensor(t, vram_bytes);
}

static void free_tensor(inkling2_tensor_t *t) {
    if (t && t->dev) {
        inkling2_q8_0_unregister_dense(t->dev);
        cudaFree(t->dev);
        t->dev = NULL;
    }
}

int inkling2_gpu_prepare(inkling2_model_t *model, int *max_context_len, int fill_ram) {
    (void)fill_ram;
    if (!model) return -1;
    if (max_context_len && *max_context_len <= 0) {
        *max_context_len = model->context_length > 0 ? (int)model->context_length : 4096;
    }
    if (model->gpu_prepared) return 0;

    if (model->gguf && !getenv("INKLING2_SKIP_WARMUP")) {
        tuff_gguf_warmup_memory(model->gguf);
    }

    size_t vram_bytes = 0;
    fprintf(stderr, "[Inkling2 GPU] Uploading dense weights to VRAM...\n");

    // token_embd.weight stays host-resident (single-row lookup per token, freeing ~492 MiB VRAM).
    model->tok_embd.dev = NULL;
    upload_tensor(&model->tok_norm, &vram_bytes);
    upload_q8_dense_tensor(&model->output, &vram_bytes);
    upload_tensor(&model->output_norm, &vram_bytes);
    upload_tensor(&model->output_res_query, &vram_bytes);

    for (uint32_t i = 0; i < model->block_count; ++i) {
        inkling2_layer_t *L = &model->layers[i];

        upload_q8_dense_tensor(&L->wq, &vram_bytes);
        upload_q8_dense_tensor(&L->wk, &vram_bytes);
        upload_q8_dense_tensor(&L->wv, &vram_bytes);
        upload_q8_dense_tensor(&L->wo, &vram_bytes);
        upload_q8_dense_tensor(&L->wqkv_gate, &vram_bytes);

        upload_tensor(&L->attn_q_clip, &vram_bytes);
        upload_tensor(&L->attn_sink_proj, &vram_bytes);

        upload_q8_dense_tensor(&L->attn_rel, &vram_bytes);
        upload_tensor(&L->attn_rel_bias, &vram_bytes);
        upload_tensor(&L->attn_rel_clip, &vram_bytes);

        upload_tensor(&L->attn_k_conv, &vram_bytes);
        upload_tensor(&L->attn_v_conv, &vram_bytes);
        upload_tensor(&L->attn_post_conv, &vram_bytes);
        upload_tensor(&L->ffn_post_conv, &vram_bytes);

        upload_tensor(&L->attn_norm, &vram_bytes);
        upload_tensor(&L->attn_q_inp_norm, &vram_bytes);
        upload_tensor(&L->attn_k_inp_norm, &vram_bytes);
        upload_tensor(&L->attn_v_inp_norm, &vram_bytes);
        upload_tensor(&L->attn_k_conv_proj, &vram_bytes);
        upload_tensor(&L->attn_v_conv_proj, &vram_bytes);

        upload_tensor(&L->attn_res_query, &vram_bytes);
        upload_tensor(&L->ffn_res_query, &vram_bytes);

        upload_tensor(&L->ffn_norm, &vram_bytes);
        upload_tensor(&L->ffn_gate_inp, &vram_bytes);
        upload_tensor(&L->ffn_exp_probs_b, &vram_bytes);
        upload_tensor(&L->ffn_gate_up_exps_scale, &vram_bytes);
        upload_tensor(&L->ffn_down_exps_scale, &vram_bytes);

        // Expert weights stay host-resident for the two-tier VRAM expert cache.
        L->ffn_gate_up_exps.dev = NULL;
        L->ffn_down_exps.dev    = NULL;
    }

    uint32_t core_len = model->loop_end - model->loop_start;
    for (uint32_t k = 0; k < core_len; ++k) {
        inkling2_loop_layer_t *LL = &model->loop_layers[k];
        upload_tensor(&LL->msg_query, &vram_bytes);
        for (int c = 0; c < INKLING2_LOOP_CTRL_COUNT; ++c) {
            upload_tensor(&LL->ctrl_down[c], &vram_bytes);
            upload_tensor(&LL->ctrl_gain[c], &vram_bytes);
            upload_tensor(&LL->ctrl_forget[c], &vram_bytes);
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    model->vram_dense_bytes = vram_bytes;
    model->gpu_prepared = 1;
    fprintf(stderr, "[Inkling2 GPU] Dense weight upload complete (%.2f MiB VRAM).\n",
            (double)vram_bytes / (1024.0 * 1024.0));
    return 0;
}

void inkling2_gpu_shutdown(inkling2_model_t *model) {
    if (!model) return;
    if (!model->gpu_prepared) return;

    fprintf(stderr, "[Inkling2 GPU] Freeing dense device weights...\n");

    free_tensor(&model->output);
    free_tensor(&model->tok_embd);
    free_tensor(&model->tok_norm);
    free_tensor(&model->output_norm);
    free_tensor(&model->output_res_query);

    for (uint32_t i = 0; i < model->block_count; ++i) {
        inkling2_layer_t *L = &model->layers[i];
        free_tensor(&L->wq);
        free_tensor(&L->wk);
        free_tensor(&L->wv);
        free_tensor(&L->wo);
        free_tensor(&L->wqkv_gate);

        free_tensor(&L->attn_q_clip);
        free_tensor(&L->attn_sink_proj);

        free_tensor(&L->attn_rel);
        free_tensor(&L->attn_rel_bias);
        free_tensor(&L->attn_rel_clip);

        free_tensor(&L->attn_k_conv);
        free_tensor(&L->attn_v_conv);
        free_tensor(&L->attn_post_conv);
        free_tensor(&L->ffn_post_conv);

        free_tensor(&L->attn_norm);
        free_tensor(&L->attn_q_inp_norm);
        free_tensor(&L->attn_k_inp_norm);
        free_tensor(&L->attn_v_inp_norm);
        free_tensor(&L->attn_k_conv_proj);
        free_tensor(&L->attn_v_conv_proj);

        free_tensor(&L->attn_res_query);
        free_tensor(&L->ffn_res_query);

        free_tensor(&L->ffn_norm);
        free_tensor(&L->ffn_gate_inp);
        free_tensor(&L->ffn_exp_probs_b);
        free_tensor(&L->ffn_gate_up_exps);
        free_tensor(&L->ffn_down_exps);
        free_tensor(&L->ffn_gate_up_exps_scale);
        free_tensor(&L->ffn_down_exps_scale);
    }

    uint32_t core_len = model->loop_end - model->loop_start;
    for (uint32_t k = 0; k < core_len; ++k) {
        inkling2_loop_layer_t *LL = &model->loop_layers[k];
        free_tensor(&LL->msg_query);
        for (int c = 0; c < INKLING2_LOOP_CTRL_COUNT; ++c) {
            free_tensor(&LL->ctrl_down[c]);
            free_tensor(&LL->ctrl_gain[c]);
            free_tensor(&LL->ctrl_forget[c]);
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    model->vram_dense_bytes = 0;
    model->gpu_prepared = 0;
}
