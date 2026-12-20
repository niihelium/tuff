#include "qwen4.h"
#include "qwen4_gpu.h"
#include "cpu_ops.h"
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float q4_fp16(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & 0x80000000U;
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = 0xE0U << 23;
    union { uint32_t i; float f; } u_norm, u_denorm;
    u_norm.i = (two_w >> 4) + exp_offset;
    const float normalized_value = u_norm.f * 0x1.0p-112f;
    u_denorm.i = (two_w >> 17) | (126U << 23);
    const float denormalized_value = u_denorm.f - 0.5f;
    return (two_w < (1U << 27)) ? (sign ? -denormalized_value : denormalized_value)
                                : (sign ? -normalized_value : normalized_value);
}

static inline float q4_bf16(uint16_t u) {
    union { uint32_t i; float f; } v;
    v.i = (uint32_t)u << 16;
    return v.f;
}

static inline float q4_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float q4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static void dequant_iq4_nl(const block_iq4_nl *x, float *y, int64_t k) {
    int64_t nb = k / QK_IQ4_NL;
    for (int64_t i = 0; i < nb; ++i) {
        float d = q4_fp16(x[i].d);
        const uint8_t *qs = x[i].qs;
        float *out = y + i * QK_IQ4_NL;
        for (int j = 0; j < QK_IQ4_NL / 2; ++j) {
            out[j]                  = d * (float)kvalues_iq4nl[qs[j] & 0x0f];
            out[j + QK_IQ4_NL / 2]  = d * (float)kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

static inline void q5k_get_scale_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

static float dot_q5_K_f32(const block_q5_K *x, const float *y, int64_t k) {
    int64_t nb = k / QK_K;
    float sum = 0.0f;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = q4_fp16(x[i].d);
        const float min = q4_fp16(x[i].dmin);
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const float *yp = y + i * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            q5k_get_scale_min(is + 0, x[i].scales, &sc, &m);
            float d1 = d * sc, m1 = min * m;
            q5k_get_scale_min(is + 1, x[i].scales, &sc, &m);
            float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) {
                float w1 = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                float w2 = d2 * (float)((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
                sum += w1 * yp[j + l] + w2 * yp[j + 32 + l];
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return sum;
}

static float dot_row(const uint8_t *row_ptr, ggml_type_t type, const float *x, int64_t in_dim) {
    switch (type) {
        case GGML_TYPE_F32: {
            const float *w = (const float *)row_ptr;
            float s = 0.0f;
            for (int64_t i = 0; i < in_dim; ++i) s += w[i] * x[i];
            return s;
        }
        case GGML_TYPE_F16: {
            const uint16_t *w = (const uint16_t *)row_ptr;
            float s = 0.0f;
            for (int64_t i = 0; i < in_dim; ++i) s += q4_fp16(w[i]) * x[i];
            return s;
        }
        case GGML_TYPE_BF16: {
            const uint16_t *w = (const uint16_t *)row_ptr;
            float s = 0.0f;
            for (int64_t i = 0; i < in_dim; ++i) s += q4_bf16(w[i]) * x[i];
            return s;
        }
        case GGML_TYPE_Q8_0: {
            const block_q8_0 *b = (const block_q8_0 *)row_ptr;
            int64_t nb = in_dim / QK8_0;
            float s = 0.0f;
            for (int64_t i = 0; i < nb; ++i) {
                float d = q4_fp16(b[i].d);
                float bs = 0.0f;
                const float *xp = x + i * QK8_0;
                for (int j = 0; j < QK8_0; ++j) bs += (float)b[i].qs[j] * xp[j];
                s += d * bs;
            }
            return s;
        }
        case GGML_TYPE_Q2_0: {
            float tmp[4096];
            if (in_dim <= 4096) {
                dequantize_q2_0((const block_q2_0 *)row_ptr, tmp, in_dim);
                float s = 0.0f;
                for (int64_t i = 0; i < in_dim; ++i) s += tmp[i] * x[i];
                return s;
            }
            float *buf = (float *)malloc((size_t)in_dim * sizeof(float));
            dequantize_q2_0((const block_q2_0 *)row_ptr, buf, in_dim);
            float s = 0.0f;
            for (int64_t i = 0; i < in_dim; ++i) s += buf[i] * x[i];
            free(buf);
            return s;
        }
        case GGML_TYPE_Q2_K: {
            float tmp[4096];
            if (in_dim <= 4096) {
                dequantize_q2_K((const block_q2_K *)row_ptr, tmp, in_dim);
                float s = 0.0f;
                for (int64_t i = 0; i < in_dim; ++i) s += tmp[i] * x[i];
                return s;
            }
            float *buf = (float *)malloc((size_t)in_dim * sizeof(float));
            dequantize_q2_K((const block_q2_K *)row_ptr, buf, in_dim);
            float s = 0.0f;
            for (int64_t i = 0; i < in_dim; ++i) s += buf[i] * x[i];
            free(buf);
            return s;
        }
        case GGML_TYPE_Q3_K: {
            float tmp[4096];
            if (in_dim <= 4096) {
                dequantize_q3_K((const block_q3_K *)row_ptr, tmp, in_dim);
                float s = 0.0f;
                for (int64_t i = 0; i < in_dim; ++i) s += tmp[i] * x[i];
                return s;
            }
            float *buf = (float *)malloc((size_t)in_dim * sizeof(float));
            dequantize_q3_K((const block_q3_K *)row_ptr, buf, in_dim);
            float s = 0.0f;
            for (int64_t i = 0; i < in_dim; ++i) s += buf[i] * x[i];
            free(buf);
            return s;
        }
        case GGML_TYPE_Q4_K: {
            float tmp[4096];
            if (in_dim <= 4096) {
                dequantize_q4_K((const block_q4_K *)row_ptr, tmp, in_dim);
                float s = 0.0f;
                for (int64_t i = 0; i < in_dim; ++i) s += tmp[i] * x[i];
                return s;
            }
            float *buf = (float *)malloc((size_t)in_dim * sizeof(float));
            dequantize_q4_K((const block_q4_K *)row_ptr, buf, in_dim);
            float s = 0.0f;
            for (int64_t i = 0; i < in_dim; ++i) s += buf[i] * x[i];
            free(buf);
            return s;
        }
        case GGML_TYPE_Q5_K:
            return dot_q5_K_f32((const block_q5_K *)row_ptr, x, in_dim);
        case GGML_TYPE_Q6_K: {
            float tmp[4096];
            if (in_dim <= 4096) {
                dequantize_q6_K((const block_q6_K *)row_ptr, tmp, in_dim);
                float s = 0.0f;
                for (int64_t i = 0; i < in_dim; ++i) s += tmp[i] * x[i];
                return s;
            }
            float *buf = (float *)malloc((size_t)in_dim * sizeof(float));
            dequantize_q6_K((const block_q6_K *)row_ptr, buf, in_dim);
            float s = 0.0f;
            for (int64_t i = 0; i < in_dim; ++i) s += buf[i] * x[i];
            free(buf);
            return s;
        }
        case GGML_TYPE_IQ4_NL: {
            float tmp[4096];
            if (in_dim <= 4096) {
                dequant_iq4_nl((const block_iq4_nl *)row_ptr, tmp, in_dim);
                float s = 0.0f;
                for (int64_t i = 0; i < in_dim; ++i) s += tmp[i] * x[i];
                return s;
            }
            return 0.0f;
        }
        default:
            return 0.0f;
    }
}

static void q4_mat_vec(const q4_tensor_t *W, const float *x, float *y) {
    const int64_t in_dim = (int64_t)W->info.dims[0];
    const int64_t n_rows = (int64_t)W->info.dims[1];
    const ggml_type_t type = (ggml_type_t)W->info.type;
    const size_t row_bytes = ggml_row_size(type, in_dim);
    const uint8_t *base = W->data;

    if (type == GGML_TYPE_Q8_0 && getenv("QWEN4_Q8_ACT")) {
        int64_t nb = in_dim / QK8_0;
        block_q8_0 *qx = (block_q8_0 *)alloca((size_t)nb * sizeof(block_q8_0));
        quantize_row_q8_0(x, qx, in_dim);
        #pragma omp parallel for schedule(static) if(n_rows >= 64)
        for (int64_t r = 0; r < n_rows; ++r) {
            const block_q8_0 *b = (const block_q8_0 *)(base + (size_t)r * row_bytes);
            float s = 0.0f;
            for (int64_t i = 0; i < nb; ++i) {
                int32_t bs = 0;
                for (int j = 0; j < QK8_0; ++j) bs += (int32_t)b[i].qs[j] * (int32_t)qx[i].qs[j];
                s += q4_fp16(b[i].d) * q4_fp16(qx[i].d) * (float)bs;
            }
            y[r] = s;
        }
        return;
    }

    #pragma omp parallel for schedule(static) if(n_rows >= 64)
    for (int64_t r = 0; r < n_rows; ++r) {
        y[r] = dot_row(base + (size_t)r * row_bytes, type, x, in_dim);
    }
}

static void q4_mat_vec_slice(const uint8_t *base, ggml_type_t type, int64_t in_dim, int64_t n_rows, const float *x, float *y) {
    const size_t row_bytes = ggml_row_size(type, in_dim);
    #pragma omp parallel for schedule(static) if(n_rows >= 64)
    for (int64_t r = 0; r < n_rows; ++r) {
        y[r] = dot_row(base + (size_t)r * row_bytes, type, x, in_dim);
    }
}

static void q4_dequant_row(const q4_tensor_t *W, int64_t row, float *out) {
    const int64_t in_dim = (int64_t)W->info.dims[0];
    const ggml_type_t type = (ggml_type_t)W->info.type;
    const size_t row_bytes = ggml_row_size(type, in_dim);
    const uint8_t *p = W->data + (size_t)row * row_bytes;
    switch (type) {
        case GGML_TYPE_F32:  memcpy(out, p, (size_t)in_dim * sizeof(float)); break;
        case GGML_TYPE_F16:  for (int64_t i = 0; i < in_dim; ++i) out[i] = q4_fp16(((const uint16_t *)p)[i]); break;
        case GGML_TYPE_BF16: for (int64_t i = 0; i < in_dim; ++i) out[i] = q4_bf16(((const uint16_t *)p)[i]); break;
        case GGML_TYPE_Q8_0: dequantize_q8_0((const block_q8_0 *)p, out, in_dim); break;
        case GGML_TYPE_Q2_0: dequantize_q2_0((const block_q2_0 *)p, out, in_dim); break;
        case GGML_TYPE_Q2_K: dequantize_q2_K((const block_q2_K *)p, out, in_dim); break;
        case GGML_TYPE_Q3_K: dequantize_q3_K((const block_q3_K *)p, out, in_dim); break;
        case GGML_TYPE_Q4_K: dequantize_q4_K((const block_q4_K *)p, out, in_dim); break;
        case GGML_TYPE_Q6_K: dequantize_q6_K((const block_q6_K *)p, out, in_dim); break;
        case GGML_TYPE_IQ4_NL: dequant_iq4_nl((const block_iq4_nl *)p, out, in_dim); break;
        default: memset(out, 0, (size_t)in_dim * sizeof(float)); break;
    }
}

static void q4_rms_norm(const float *x, const float *w, float *y, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    if (w) {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

static bool q4_bind(const gguf_context_t *gguf, q4_tensor_t *t, const char *name, bool required) {
    const gguf_tensor_info_t *info = tuff_gguf_get_tensor(gguf, name);
    if (!info) {
        if (required) {
            fprintf(stderr, "[qwen4 FATAL] missing tensor '%s'\n", name);
            return false;
        }
        memset(t, 0, sizeof(*t));
        return false;
    }
    t->info = *info;
    t->data = tuff_gguf_tensor_data(gguf, info);
    return true;
}

qwen4_model_t* qwen4_model_load(const char *gguf_path) {
    gguf_context_t *gguf = tuff_gguf_parse_file(gguf_path);
    if (!gguf) return NULL;

    qwen4_model_t *m = (qwen4_model_t *)calloc(1, sizeof(qwen4_model_t));
    m->gguf = gguf;
    const gguf_kv_t *akv = tuff_gguf_get_kv(gguf, "general.architecture");
    const char *ns = (akv && akv->type == GGUF_TYPE_STRING) ? akv->val.str : "qwen4exp";
    snprintf(m->arch_prefix, sizeof(m->arch_prefix), "%.31s", ns);

    char kv_name[160];
    #define Q4_U32(fld, suf, def) do { snprintf(kv_name, sizeof(kv_name), "%s." suf, m->arch_prefix); m->fld = tuff_gguf_get_kv_u32(gguf, kv_name, def); } while (0)
    #define Q4_F32(fld, suf, def) do { snprintf(kv_name, sizeof(kv_name), "%s." suf, m->arch_prefix); m->fld = tuff_gguf_get_kv_f32(gguf, kv_name, def); } while (0)

    Q4_U32(block_count,        "block_count", 40);
    uint32_t nextn_layers = 0;
    {
        char nkv[160];
        snprintf(nkv, sizeof(nkv), "%s.nextn_predict_layers", m->arch_prefix);
        nextn_layers = tuff_gguf_get_kv_u32(gguf, nkv, 0);
    }
    if (nextn_layers > 0 && m->block_count > nextn_layers) {
        m->block_count -= nextn_layers;
        m->nextn_predict_layers = nextn_layers;
    }
    Q4_U32(n_embd,             "embedding_length", 2048);
    Q4_U32(context_length,     "context_length", 1048576);
    Q4_U32(head_count,         "attention.head_count", 16);
    Q4_U32(head_count_kv,      "attention.head_count_kv", 2);
    Q4_U32(key_length,         "attention.key_length", 256);
    Q4_U32(value_length,       "attention.value_length", 256);
    Q4_F32(rope_freq_base,     "rope.freq_base", 1e7f);
    Q4_U32(rope_dim_count,     "rope.dimension_count", 64);
    Q4_F32(rms_norm_eps,       "attention.layer_norm_rms_epsilon", 1e-6f);
    Q4_U32(hc_count,           "hc_count", 4);
    Q4_U32(hc_lowrank,         "hc_lowrank", 256);
    Q4_U32(expert_count,       "expert_count", 256);
    Q4_U32(expert_used_count,  "expert_used_count", 8);
    Q4_U32(expert_ffn_len,     "expert_feed_forward_length", 512);
    Q4_U32(ssm_conv_kernel,    "ssm.conv_kernel", 4);
    Q4_U32(ssm_state_size,     "ssm.state_size", 128);
    Q4_U32(ssm_group_count,    "ssm.group_count", 16);
    Q4_U32(ssm_time_step_rank, "ssm.time_step_rank", 32);
    Q4_U32(ssm_inner_size,     "ssm.inner_size", 4096);
    Q4_U32(idx_head_count,     "attention.indexer.head_count", 0);
    Q4_U32(idx_key_length,     "attention.indexer.key_length", 128);
    Q4_U32(idx_top_k,          "attention.indexer.top_k", 2048);
    Q4_U32(ple_ngram_size,     "ple.ngram_size", 3);
    Q4_U32(ple_heads_per_ngram,"ple.heads_per_ngram", 8);
    Q4_U32(ple_conv_kernel,    "ple.conv_kernel", 4);
    m->ple_eos_token_id = (int32_t)tuff_gguf_get_kv_u32(gguf, "qwen4exp.ple.eos_token_id", 248044);
    if (m->ple_ngram_size >= 2) {
        m->ple_n_heads = (m->ple_ngram_size - 1) * m->ple_heads_per_ngram;
    }

    // Load PLE arrays
    const gguf_kv_t *kv;
    snprintf(kv_name, sizeof(kv_name), "%s.ple.layers", m->arch_prefix);
    if ((kv = tuff_gguf_get_kv(gguf, kv_name)) && kv->type == GGUF_TYPE_ARRAY && kv->val.arr.data) {
        for (uint64_t i = 0; i < kv->val.arr.len; ++i) {
            uint32_t lid = ((const uint32_t *)kv->val.arr.data)[i];
            if (lid < 64) m->ple_layer_flags[lid] = 1;
        }
    }
    snprintf(kv_name, sizeof(kv_name), "%s.ple.layer_multipliers", m->arch_prefix);
    if ((kv = tuff_gguf_get_kv(gguf, kv_name)) && kv->type == GGUF_TYPE_ARRAY && kv->val.arr.data) {
        for (uint64_t i = 0; i < kv->val.arr.len && i < 8; ++i)
            m->ple_multipliers[i] = ((const uint64_t *)kv->val.arr.data)[i];
    }
    snprintf(kv_name, sizeof(kv_name), "%s.ple.head_offsets", m->arch_prefix);
    if ((kv = tuff_gguf_get_kv(gguf, kv_name)) && kv->type == GGUF_TYPE_ARRAY && kv->val.arr.data) {
        for (uint64_t i = 0; i < kv->val.arr.len && i < 32; ++i)
            m->ple_head_offsets[i] = ((const uint64_t *)kv->val.arr.data)[i];
    }
    snprintf(kv_name, sizeof(kv_name), "%s.ple.head_vocab_sizes", m->arch_prefix);
    if ((kv = tuff_gguf_get_kv(gguf, kv_name)) && kv->type == GGUF_TYPE_ARRAY && kv->val.arr.data) {
        for (uint64_t i = 0; i < kv->val.arr.len && i < 32; ++i)
            m->ple_head_vocab_sizes[i] = ((const uint64_t *)kv->val.arr.data)[i];
    }

    #undef Q4_U32
    #undef Q4_F32

    bool ok = true;
    ok &= q4_bind(gguf, &m->token_embd, "token_embd.weight", true);
    ok &= q4_bind(gguf, &m->output_hc_norm, "output_hc_norm.weight", true);
    ok &= q4_bind(gguf, &m->output_hc_down, "output_hc_down.weight", true);
    ok &= q4_bind(gguf, &m->output_hc_up,   "output_hc_up.weight", true);
    ok &= q4_bind(gguf, &m->output_weight,  "output.weight", true);
    q4_bind(gguf, &m->per_layer_token_embd, "per_layer_token_embd.weight", false);
    if (m->per_layer_token_embd.data) {
        m->ple_head_dim = (uint32_t)m->per_layer_token_embd.info.dims[0];
    }
    m->vocab_size = (uint32_t)m->token_embd.info.dims[1];

    m->layers = (q4_layer_t *)calloc(m->block_count, sizeof(q4_layer_t));
    // Optional per-layer QSA compression ratios (qwen4exp); 0 = no indexer.
    const int32_t *compress_ratios = NULL;
    uint64_t compress_ratios_len = 0;
    snprintf(kv_name, sizeof(kv_name), "%s.attention.compress_ratios", m->arch_prefix);
    if ((kv = tuff_gguf_get_kv(gguf, kv_name)) && kv->type == GGUF_TYPE_ARRAY && kv->val.arr.data) {
        if (kv->val.arr.item_type == GGUF_TYPE_INT32 || kv->val.arr.item_type == GGUF_TYPE_UINT32) {
            compress_ratios = (const int32_t *)kv->val.arr.data;
            compress_ratios_len = kv->val.arr.len;
        }
    }
    char tname[128];
    for (uint32_t idx = 0; idx < m->block_count + (m->nextn_predict_layers > 0 ? 1 : 0) && ok; ++idx) {
        q4_layer_t *l = (idx < m->block_count) ? &m->layers[idx] : &m->mtp_layer;
        uint32_t i = idx;
        l->is_ple = (i < 64 && m->ple_layer_flags[i] != 0);

        snprintf(tname, sizeof(tname), "blk.%u.hc_attn_norm.weight", i); ok &= q4_bind(gguf, &l->hc_attn_norm, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.hc_attn_down_inject.weight", i); ok &= q4_bind(gguf, &l->hc_attn_down_inject, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.hc_attn_up.weight", i); ok &= q4_bind(gguf, &l->hc_attn_up, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.hc_ffn_norm.weight", i); ok &= q4_bind(gguf, &l->hc_ffn_norm, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.hc_ffn_down_inject.weight", i); ok &= q4_bind(gguf, &l->hc_ffn_down_inject, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.hc_ffn_up.weight", i); ok &= q4_bind(gguf, &l->hc_ffn_up, tname, true);

        if (l->is_ple) {
            snprintf(tname, sizeof(tname), "blk.%u.ple_key.weight", i); ok &= q4_bind(gguf, &l->ple_key, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.ple_value.weight", i); ok &= q4_bind(gguf, &l->ple_value, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.ple_norm_key.weight", i); ok &= q4_bind(gguf, &l->ple_norm_key, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.ple_norm_query.weight", i); ok &= q4_bind(gguf, &l->ple_norm_query, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.ple_norm_conv.weight", i); ok &= q4_bind(gguf, &l->ple_norm_conv, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.ple_conv1d.weight", i); ok &= q4_bind(gguf, &l->ple_conv1d, tname, true);
        }

        snprintf(tname, sizeof(tname), "blk.%u.attn_q.weight", i);
        if (tuff_gguf_get_tensor(gguf, tname)) {
            l->is_attn = true;
            ok &= q4_bind(gguf, &l->attn_q, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.attn_k.weight", i); ok &= q4_bind(gguf, &l->attn_k, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.attn_v.weight", i); ok &= q4_bind(gguf, &l->attn_v, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.attn_output.weight", i); ok &= q4_bind(gguf, &l->attn_output, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.attn_q_norm.weight", i); ok &= q4_bind(gguf, &l->attn_q_norm, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.attn_k_norm.weight", i); ok &= q4_bind(gguf, &l->attn_k_norm, tname, true);
            uint32_t ratio = 0;
            if (compress_ratios && i < compress_ratios_len && compress_ratios[i] > 0)
                ratio = (uint32_t)compress_ratios[i];
            l->compress_ratio = ratio;
            l->is_qsa = false;
            if (ratio > 0) {
                snprintf(tname, sizeof(tname), "blk.%u.indexer.q_proj.weight", i);
                if (tuff_gguf_get_tensor(gguf, tname)) {
                    ok &= q4_bind(gguf, &l->ix_q_proj, tname, true);
                    snprintf(tname, sizeof(tname), "blk.%u.indexer.k_proj.weight", i);
                    ok &= q4_bind(gguf, &l->ix_k_proj, tname, true);
                    snprintf(tname, sizeof(tname), "blk.%u.indexer.q_norm.weight", i);
                    ok &= q4_bind(gguf, &l->ix_q_norm, tname, true);
                    snprintf(tname, sizeof(tname), "blk.%u.indexer.k_norm.weight", i);
                    ok &= q4_bind(gguf, &l->ix_k_norm, tname, true);
                    l->is_qsa = true;
                    if (m->idx_block == 0) m->idx_block = ratio;
                    m->qsa_layer_count++;
                }
            }
        } else {
            l->is_attn = false;
            snprintf(tname, sizeof(tname), "blk.%u.attn_qkv_gate.weight", i); ok &= q4_bind(gguf, &l->attn_qkv_gate, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.ssm_beta_alpha.weight", i); ok &= q4_bind(gguf, &l->ssm_beta_alpha, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.ssm_conv1d.weight", i); ok &= q4_bind(gguf, &l->ssm_conv1d, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.ssm_a", i); ok &= q4_bind(gguf, &l->ssm_a, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.ssm_dt.bias", i); ok &= q4_bind(gguf, &l->ssm_dt_bias, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.ssm_norm.weight", i); ok &= q4_bind(gguf, &l->ssm_norm, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.ssm_out.weight", i); ok &= q4_bind(gguf, &l->ssm_out, tname, true);
        }

        snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_inp.weight", i); ok &= q4_bind(gguf, &l->ffn_gate_inp, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_exps.weight", i); ok &= q4_bind(gguf, &l->ffn_gate_exps, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_up_exps.weight", i); ok &= q4_bind(gguf, &l->ffn_up_exps, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_down_exps.weight", i); ok &= q4_bind(gguf, &l->ffn_down_exps, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_inp_shexp.weight", i); ok &= q4_bind(gguf, &l->ffn_gate_inp_shexp, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_shexp.weight", i); ok &= q4_bind(gguf, &l->ffn_gate_shexp, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_up_shexp.weight", i); ok &= q4_bind(gguf, &l->ffn_up_shexp, tname, true);
        snprintf(tname, sizeof(tname), "blk.%u.ffn_down_shexp.weight", i); ok &= q4_bind(gguf, &l->ffn_down_shexp, tname, true);

        if (idx == m->block_count) {
            snprintf(tname, sizeof(tname), "blk.%u.nextn.enorm.weight", i); ok &= q4_bind(gguf, &l->nextn_enorm, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.nextn.hnorm.weight", i); ok &= q4_bind(gguf, &l->nextn_hnorm, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.nextn.eh_proj.weight", i); ok &= q4_bind(gguf, &l->nextn_eh_proj, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.nextn.hc_head_norm.weight", i); ok &= q4_bind(gguf, &l->nextn_hc_head_norm, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.nextn.hc_head_down.weight", i); ok &= q4_bind(gguf, &l->nextn_hc_head_down, tname, true);
            snprintf(tname, sizeof(tname), "blk.%u.nextn.hc_head_up.weight", i); ok &= q4_bind(gguf, &l->nextn_hc_head_up, tname, true);
        }
    }
    if (!ok) {
        qwen4_model_free(m);
        return NULL;
    }
    return m;
}

void qwen4_model_free(qwen4_model_t *m) {
    if (!m) return;
    if (m->layers) free(m->layers);
    if (m->gguf) tuff_gguf_free(m->gguf);
    free(m);
}

void qwen4_model_print_inspection(const qwen4_model_t *m) {
    if (!m) return;
    printf("[qwen4] arch=%s layers=%u embd=%u vocab=%u hc=%u experts=%u/%u ple_heads=%u qsa_layers=%u idx_heads=%u idx_klen=%u top_k=%u block=%u\n",
           m->arch_prefix, m->block_count, m->n_embd, m->vocab_size, m->hc_count,
           m->expert_count, m->expert_used_count, m->ple_n_heads, m->qsa_layer_count,
           m->idx_head_count, m->idx_key_length, m->idx_top_k, m->idx_block);
}

#define Q4_SUF_HT_SZ   16384
#define Q4_SUF_HT_MASK (Q4_SUF_HT_SZ - 1)
#define Q4_SUF_MAX_WIN 8
#define Q4_SUF_MAX_CAP 3

struct qwen4_engine {
    const qwen4_model_t *m;
    int max_seq_len;
    qwen4_gpu_ctx_t *gpu;
    float *res_hc;          // [hc_count * n_embd]
    float *ple_emb;         // [ple_n_heads * ple_head_dim]
    float *ple_conv_hist;   // [hist * hc_dim], hist = (ple_conv_kernel - 1) * ple_ngram_size
    int32_t *tok_hist;      // [max_seq_len]
    float **conv_states;    // per layer [ (conv_kernel-1) * 8192 ]
    float **ssm_states;     // per layer [ 32 * 128 * 128 ]
    float **k_caches;       // per layer [ max_seq_len * 2 * 256 ]
    float **v_caches;       // per layer [ max_seq_len * 2 * 256 ]
    float *logits;          // [vocab_size]
    int32_t pending_draft;
    int     pending_draft_pos;

    // H29: Hierarchical prompt-seeded suffix / n-gram lookup state
    int32_t *suf_hist;      // [suf_cap] committed token history
    int      suf_cap;
    int      suf_len;
    int32_t *suf_ht3;       // [Q4_SUF_HT_SZ * 2] last 2 positions per 3-gram hash (-1 = empty)
    int32_t *suf_ht2;       // [Q4_SUF_HT_SZ]     last position per 2-gram hash (-1 = empty)
    uint64_t suf_steps;
    uint64_t suf_drafted;
    uint64_t suf_accepted;
};

static inline uint32_t q4_suf_hash2(int32_t a, int32_t b) {
    uint32_t h = (uint32_t)a * 2654435761u ^ ((uint32_t)b * 2246822519u);
    h ^= h >> 16;
    return h & Q4_SUF_HT_MASK;
}

static inline uint32_t q4_suf_hash3(int32_t a, int32_t b, int32_t c) {
    uint32_t h = (uint32_t)a * 2654435761u ^ ((uint32_t)b * 2246822519u) ^ ((uint32_t)c * 3266489917u);
    h ^= h >> 16;
    return h & Q4_SUF_HT_MASK;
}

static inline int q4_suffix_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("TUFF_QWEN4_SUFFIX");
        // Opt-in (=1): draft accuracy is 97.1% (3.23 tok/step) on copy/JSON,
        // but current batch4 verify scales 3.28x vs batch2 in tuff.
        v = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return v;
}

static inline int q4_suffix_min_n(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("TUFF_QWEN4_SUFFIX_MIN");
        int n = (e && e[0]) ? atoi(e) : 3;
        if (n < 2) n = 2;
        if (n > Q4_SUF_MAX_WIN) n = Q4_SUF_MAX_WIN;
        v = n;
    }
    return v;
}

static inline int q4_suffix_override_min(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("TUFF_QWEN4_SUFFIX_OVERRIDE_MIN");
        int n = (e && e[0]) ? atoi(e) : 5;
        if (n < 2) n = 2;
        if (n > Q4_SUF_MAX_WIN) n = Q4_SUF_MAX_WIN;
        v = n;
    }
    return v;
}

static inline int q4_suffix_max_draft(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("TUFF_QWEN4_SUFFIX_MAX");
        int n = (e && e[0]) ? atoi(e) : Q4_SUF_MAX_CAP;
        if (n < 1) n = 1;
        if (n > Q4_SUF_MAX_CAP) n = Q4_SUF_MAX_CAP;
        v = n;
    }
    return v;
}

static void q4_suf_reset(qwen4_engine_t *e) {
    if (!e) return;
    e->suf_len = 0;
    if (e->suf_ht3) memset(e->suf_ht3, 0xff, (size_t)Q4_SUF_HT_SZ * 2 * sizeof(int32_t));
    if (e->suf_ht2) memset(e->suf_ht2, 0xff, (size_t)Q4_SUF_HT_SZ * sizeof(int32_t));
}

static inline void q4_suf_record_one(qwen4_engine_t *e, int32_t tok, int pos) {
    if (!e->suf_hist || pos < 0 || pos >= e->suf_cap) return;
    e->suf_hist[pos] = tok;
    if (pos >= e->suf_len) e->suf_len = pos + 1;
    if (pos >= 1 && e->suf_ht2) {
        uint32_t h2 = q4_suf_hash2(e->suf_hist[pos - 1], tok);
        e->suf_ht2[h2] = pos;
    }
    if (pos >= 2 && e->suf_ht3) {
        uint32_t h3 = q4_suf_hash3(e->suf_hist[pos - 2], e->suf_hist[pos - 1], tok);
        int32_t prev = e->suf_ht3[h3 * 2];
        if (prev != pos) {
            e->suf_ht3[h3 * 2 + 1] = prev;
            e->suf_ht3[h3 * 2] = pos;
        }
    }
}

static void q4_suf_record_batch(qwen4_engine_t *e, const int32_t *tokens, int n, int pos0) {
    if (!e || !e->suf_hist || !tokens || n <= 0) return;
    for (int i = 0; i < n; ++i) q4_suf_record_one(e, tokens[i], pos0 + i);
}

// Propose up to max_draft continuation tokens following a suffix ending at `pos` (where hist[pos]==curr_token).
static int q4_suf_propose(const qwen4_engine_t *e, int32_t curr_token, int pos,
                          int32_t *out, int max_draft, int min_n) {
    if (!e || !e->suf_hist || max_draft <= 0 || pos < 1 || pos >= e->suf_cap) return 0;
    const int32_t *h = e->suf_hist;
    int best_len = 0;
    int best_end = -1; // historical index matching `pos` (continuation starts at best_end + 1)

    if (pos >= 2 && e->suf_ht3) {
        uint32_t h3 = q4_suf_hash3(h[pos - 2], h[pos - 1], curr_token);
        for (int s = 0; s < 2; ++s) {
            int cand = e->suf_ht3[h3 * 2 + s];
            if (cand < 2 || cand >= pos || cand + 1 >= e->suf_len) continue;
            if (h[cand] != curr_token || h[cand - 1] != h[pos - 1] || h[cand - 2] != h[pos - 2]) continue;
            int mlen = 3;
            while (mlen < Q4_SUF_MAX_WIN && cand - mlen >= 0 && pos - mlen >= 0 &&
                   h[cand - mlen] == h[pos - mlen]) {
                mlen++;
            }
            if (mlen >= min_n && (mlen > best_len || (mlen == best_len && cand > best_end))) {
                best_len = mlen;
                best_end = cand;
            }
        }
    }

    if (best_end < 0 && min_n <= 2 && e->suf_ht2) {
        uint32_t h2 = q4_suf_hash2(h[pos - 1], curr_token);
        int cand = e->suf_ht2[h2];
        if (cand >= 1 && cand < pos && cand + 1 < e->suf_len &&
            h[cand] == curr_token && h[cand - 1] == h[pos - 1]) {
            best_len = 2;
            best_end = cand;
        }
    }

    if (best_end < 0) return 0;
    int avail = pos - (best_end + 1); // safe: allow continuation even if wrapping into recent tokens
    int limit = max_draft;
    if (best_end + 1 + limit > e->suf_len) limit = e->suf_len - (best_end + 1);
    if (pos + limit + 1 >= e->max_seq_len) limit = e->max_seq_len - pos - 2;
    (void)avail;
    if (limit <= 0) return 0;
    for (int i = 0; i < limit; ++i) out[i] = h[best_end + 1 + i];
    return limit;
}

qwen4_engine_t* qwen4_engine_init(const qwen4_model_t *m, int max_seq_len) {
    qwen4_engine_t *e = (qwen4_engine_t *)calloc(1, sizeof(qwen4_engine_t));
    e->m = m;
    e->max_seq_len = max_seq_len > 0 ? max_seq_len : 2048;
    e->pending_draft = -1;
    e->pending_draft_pos = -1;
    e->suf_cap = e->max_seq_len > 131072 ? 131072 : e->max_seq_len;
    e->suf_hist = (int32_t *)calloc((size_t)e->suf_cap, sizeof(int32_t));
    e->suf_ht3  = (int32_t *)malloc((size_t)Q4_SUF_HT_SZ * 2 * sizeof(int32_t));
    e->suf_ht2  = (int32_t *)malloc((size_t)Q4_SUF_HT_SZ * sizeof(int32_t));
    q4_suf_reset(e);
    e->gpu = qwen4_gpu_init(m, e->max_seq_len);
    if (e->gpu) return e;
    const uint32_t hc_dim = m->hc_count * m->n_embd;
    e->res_hc = (float *)calloc(hc_dim, sizeof(float));
    e->ple_emb = (float *)calloc(m->ple_n_heads * m->ple_head_dim + 1, sizeof(float));
    uint32_t ple_hist = (m->ple_conv_kernel > 0 ? m->ple_conv_kernel - 1 : 3) * m->ple_ngram_size;
    e->ple_conv_hist = (float *)calloc((size_t)ple_hist * hc_dim, sizeof(float));
    e->tok_hist = (int32_t *)calloc((size_t)e->max_seq_len, sizeof(int32_t));
    e->logits = (float *)calloc(m->vocab_size, sizeof(float));

    e->conv_states = (float **)calloc(m->block_count, sizeof(float *));
    e->ssm_states  = (float **)calloc(m->block_count, sizeof(float *));
    e->k_caches    = (float **)calloc(m->block_count, sizeof(float *));
    e->v_caches    = (float **)calloc(m->block_count, sizeof(float *));

    uint32_t conv_ch = m->ssm_state_size * m->ssm_group_count * 2 + m->ssm_state_size * m->ssm_time_step_rank;
    uint32_t kv_dim  = m->head_count_kv * m->key_length;
    for (uint32_t i = 0; i < m->block_count; ++i) {
        if (m->layers[i].is_attn) {
            e->k_caches[i] = (float *)calloc((size_t)e->max_seq_len * kv_dim, sizeof(float));
            e->v_caches[i] = (float *)calloc((size_t)e->max_seq_len * kv_dim, sizeof(float));
        } else {
            e->conv_states[i] = (float *)calloc((size_t)(m->ssm_conv_kernel - 1) * conv_ch, sizeof(float));
            e->ssm_states[i]  = (float *)calloc((size_t)m->ssm_time_step_rank * m->ssm_state_size * m->ssm_state_size, sizeof(float));
        }
    }
    omp_set_num_threads(8);
    return e;
}

void qwen4_engine_reset(qwen4_engine_t *e) {
    if (!e) return;
    e->pending_draft = -1;
    e->pending_draft_pos = -1;
    q4_suf_reset(e);
    if (e->gpu) { qwen4_gpu_reset(e->gpu); return; }
    const qwen4_model_t *m = e->m;
    const uint32_t hc_dim = m->hc_count * m->n_embd;
    uint32_t ple_hist = (m->ple_conv_kernel > 0 ? m->ple_conv_kernel - 1 : 3) * m->ple_ngram_size;
    memset(e->ple_conv_hist, 0, (size_t)ple_hist * hc_dim * sizeof(float));
    uint32_t conv_ch = m->ssm_state_size * m->ssm_group_count * 2 + m->ssm_state_size * m->ssm_time_step_rank;
    uint32_t kv_dim  = m->head_count_kv * m->key_length;
    for (uint32_t i = 0; i < m->block_count; ++i) {
        if (e->k_caches[i]) memset(e->k_caches[i], 0, (size_t)e->max_seq_len * kv_dim * sizeof(float));
        if (e->v_caches[i]) memset(e->v_caches[i], 0, (size_t)e->max_seq_len * kv_dim * sizeof(float));
        if (e->conv_states[i]) memset(e->conv_states[i], 0, (size_t)(m->ssm_conv_kernel - 1) * conv_ch * sizeof(float));
        if (e->ssm_states[i]) memset(e->ssm_states[i], 0, (size_t)m->ssm_time_step_rank * m->ssm_state_size * m->ssm_state_size * sizeof(float));
    }
}

void qwen4_engine_free(qwen4_engine_t *e) {
    if (!e) return;
    free(e->suf_hist);
    free(e->suf_ht3);
    free(e->suf_ht2);
    if (e->gpu) {
        qwen4_gpu_free(e->gpu);
        qwen4_cpu_pool_shutdown();
        free(e);
        return;
    }
    const qwen4_model_t *m = e->m;
    for (uint32_t i = 0; i < m->block_count; ++i) {
        free(e->conv_states[i]); free(e->ssm_states[i]);
        free(e->k_caches[i]); free(e->v_caches[i]);
    }
    free(e->conv_states); free(e->ssm_states);
    free(e->k_caches); free(e->v_caches);
    free(e->res_hc); free(e->ple_emb); free(e->ple_conv_hist); free(e->tok_hist); free(e->logits);
    free(e);
}

static void hc_mix_op(
    const qwen4_model_t *m, const float *res_hc,
    const q4_tensor_t *w_norm, const q4_tensor_t *w_down_inject, const q4_tensor_t *w_up,
    float *cur_out, float *inject_out
) {
    const uint32_t hc = m->hc_count;
    const uint32_t n_embd = m->n_embd;
    const float *wn = (const float *)w_norm->data;
    float xn[8192];
    for (uint32_t s = 0; s < hc; ++s) {
        q4_rms_norm(res_hc + s * n_embd, wn + s * n_embd, xn + s * n_embd, (int)n_embd, m->rms_norm_eps);
    }

    float lo_inj[264];
    q4_mat_vec(w_down_inject, xn, lo_inj);
    const float inv_hc = 1.0f / (float)hc;
    uint32_t n_lo = (uint32_t)w_down_inject->info.dims[1] - (inject_out ? hc : 0);
    for (uint32_t i = 0; i < n_lo; ++i) lo_inj[i] = q4_silu(lo_inj[i] * inv_hc);
    if (inject_out) {
        for (uint32_t s = 0; s < hc; ++s) inject_out[s] = lo_inj[n_lo + s] * inv_hc;
    }

    float gate[8192];
    q4_mat_vec(w_up, lo_inj, gate);
    memset(cur_out, 0, n_embd * sizeof(float));
    for (uint32_t s = 0; s < hc; ++s) {
        for (uint32_t j = 0; j < n_embd; ++j) {
            cur_out[j] += xn[s * n_embd + j] * q4_sigmoid(gate[s * n_embd + j]);
        }
    }
    for (uint32_t j = 0; j < n_embd; ++j) cur_out[j] *= inv_hc;
}

static void hc_combine_op(uint32_t hc, uint32_t n_embd, float *res_hc, const float *block_out, const float *inject) {
    for (uint32_t s = 0; s < hc; ++s) {
        float w = 2.0f * q4_sigmoid(inject[s]);
        for (uint32_t j = 0; j < n_embd; ++j) {
            res_hc[s * n_embd + j] += block_out[j] * w;
        }
    }
}

static void apply_ple(qwen4_engine_t *e, const q4_layer_t *l, int pos) {
    const qwen4_model_t *m = e->m;
    const uint32_t hc = m->hc_count;
    const uint32_t n_embd = m->n_embd;
    const uint32_t hc_dim = hc * n_embd;

    // 1. N-gram hash lookup into per_layer_token_embd
    if (m->per_layer_token_embd.data && m->ple_n_heads > 0) {
        int64_t ctx[8];
        ctx[0] = e->tok_hist[pos];
        bool cut = false;
        for (uint32_t s = 1; s < m->ple_ngram_size; ++s) {
            int p = pos - (int)s;
            int32_t t = (cut || p < 0) ? -1 : e->tok_hist[p];
            if (t < 0 || t == m->ple_eos_token_id) { cut = true; t = m->ple_eos_token_id; }
            ctx[s] = t;
        }
        for (uint32_t n = 2; n <= m->ple_ngram_size; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * m->ple_multipliers[0];
            for (uint32_t j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * m->ple_multipliers[j];
            uint32_t base = (n - 2) * m->ple_heads_per_ngram;
            for (uint32_t g = 0; g < m->ple_heads_per_ngram; ++g) {
                uint32_t h_i = base + g;
                uint64_t row = (mixed % m->ple_head_vocab_sizes[h_i]) + m->ple_head_offsets[h_i];
                q4_dequant_row(&m->per_layer_token_embd, (int64_t)row, e->ple_emb + h_i * m->ple_head_dim);
            }
        }
    }

    float key[8192], val[2048], qnorm[8192], knorm[8192], gated[8192], norm_conv[8192];
    q4_mat_vec(&l->ple_key, e->ple_emb, key);
    q4_mat_vec(&l->ple_value, e->ple_emb, val);

    const float *wn_k = (const float *)l->ple_norm_key.data;
    const float *wn_q = (const float *)l->ple_norm_query.data;
    const float *wn_c = (const float *)l->ple_norm_conv.data;
    const float inv_sqrt_d = 1.0f / sqrtf((float)n_embd);

    for (uint32_t s = 0; s < hc; ++s) {
        q4_rms_norm(key + s * n_embd, wn_k + s * n_embd, knorm + s * n_embd, (int)n_embd, m->rms_norm_eps);
        q4_rms_norm(e->res_hc + s * n_embd, wn_q + s * n_embd, qnorm + s * n_embd, (int)n_embd, m->rms_norm_eps);

        double dot = 0.0;
        for (uint32_t j = 0; j < n_embd; ++j) dot += (double)knorm[s * n_embd + j] * (double)qnorm[s * n_embd + j];
        float sc = (float)dot * inv_sqrt_d;
        float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        float g = q4_sigmoid((sc >= 0.0f ? 1.0f : -1.0f) * mag);
        for (uint32_t j = 0; j < n_embd; ++j) gated[s * n_embd + j] = val[j] * g;
        q4_rms_norm(gated + s * n_embd, wn_c + s * n_embd, norm_conv + s * n_embd, (int)n_embd, m->rms_norm_eps);
    }

    // Dilated causal conv1d: kern=4, dil=3 -> hist=(4-1)*3=9
    const uint32_t kern = m->ple_conv_kernel;
    const uint32_t dil = m->ple_ngram_size;
    const uint32_t hist = (kern - 1) * dil;
    const uint16_t *cw = (const uint16_t *)l->ple_conv1d.data; // [kern, hc_dim] F16 or BF16
    const int cw_bf16 = ((ggml_type_t)l->ple_conv1d.info.type == GGML_TYPE_BF16);

    for (uint32_t c = 0; c < hc_dim; ++c) {
        float *ch = e->ple_conv_hist + (size_t)c * hist;
        float acc = 0.0f;
        for (uint32_t k = 0; k < kern - 1; ++k) {
            uint32_t idx = k * dil; // distance (kern-1-k)*dil back -> stored at idx
            uint16_t wb = cw[(size_t)c * kern + k];
            acc += (cw_bf16 ? q4_bf16(wb) : q4_fp16(wb)) * ch[idx];
        }
        {
            uint16_t wb = cw[(size_t)c * kern + (kern - 1)];
            acc += (cw_bf16 ? q4_bf16(wb) : q4_fp16(wb)) * norm_conv[c];
        }
        // shift history left by 1, push norm_conv[c] at tail
        if (hist > 1) memmove(ch, ch + 1, (hist - 1) * sizeof(float));
        if (hist > 0) ch[hist - 1] = norm_conv[c];

        e->res_hc[c] += gated[c] + q4_silu(acc);
    }
}

int32_t qwen4_engine_forward_token(qwen4_engine_t *e, int32_t token, int pos, float *logits_out) {
    if (e->gpu) {
        q4_suf_record_one(e, token, pos);
        return qwen4_gpu_forward_token(e->gpu, token, pos, logits_out);
    }
    const qwen4_model_t *m = e->m;
    const uint32_t n_embd = m->n_embd;
    const uint32_t hc = m->hc_count;
    if (pos < e->max_seq_len) e->tok_hist[pos] = token;

    float inpL[2048];
    q4_dequant_row(&m->token_embd, token, inpL);
    for (uint32_t s = 0; s < hc; ++s) memcpy(e->res_hc + s * n_embd, inpL, n_embd * sizeof(float));

    float cur[2048], block_out[2048], inject[8];
    for (uint32_t il = 0; il < m->block_count; ++il) {
        const q4_layer_t *l = &m->layers[il];
        if (l->is_ple) apply_ple(e, l, pos);

        hc_mix_op(m, e->res_hc, &l->hc_attn_norm, &l->hc_attn_down_inject, &l->hc_attn_up, cur, inject);

        if (l->is_attn) {
            // Full GQA Attention + gate
            float qfull[16384], kcur[512], vcur[512];
            q4_mat_vec(&l->attn_q, cur, qfull);
            q4_mat_vec(&l->attn_k, cur, kcur);
            q4_mat_vec(&l->attn_v, cur, vcur);

            const uint32_t hd = m->key_length; // 256
            const uint32_t nh = m->head_count; // 16
            const uint32_t nkv = m->head_count_kv; // 2
            const uint32_t half_rot = m->rope_dim_count / 2; // 32
            const float *qn_w = (const float *)l->attn_q_norm.data;
            const float *kn_w = (const float *)l->attn_k_norm.data;

            float q[4096], gate[4096];
            for (uint32_t h = 0; h < nh; ++h) {
                const float *qh = qfull + h * 2 * hd;
                const float *gh = qh + hd;
                memcpy(gate + h * hd, gh, hd * sizeof(float));
                q4_rms_norm(qh, qn_w, q + h * hd, (int)hd, m->rms_norm_eps);
                for (uint32_t p = 0; p < half_rot; ++p) {
                    float freq = (float)pos / powf(m->rope_freq_base, (2.0f * p) / (float)m->rope_dim_count);
                    float cs = cosf(freq), sn = sinf(freq);
                    float x0 = q[h * hd + p], x1 = q[h * hd + p + half_rot];
                    q[h * hd + p] = x0 * cs - x1 * sn;
                    q[h * hd + p + half_rot] = x0 * sn + x1 * cs;
                }
            }
            float k[512];
            for (uint32_t h = 0; h < nkv; ++h) {
                q4_rms_norm(kcur + h * hd, kn_w, k + h * hd, (int)hd, m->rms_norm_eps);
                for (uint32_t p = 0; p < half_rot; ++p) {
                    float freq = (float)pos / powf(m->rope_freq_base, (2.0f * p) / (float)m->rope_dim_count);
                    float cs = cosf(freq), sn = sinf(freq);
                    float x0 = k[h * hd + p], x1 = k[h * hd + p + half_rot];
                    k[h * hd + p] = x0 * cs - x1 * sn;
                    k[h * hd + p + half_rot] = x0 * sn + x1 * cs;
                }
            }
            uint32_t kv_dim = nkv * hd;
            memcpy(e->k_caches[il] + (size_t)pos * kv_dim, k, kv_dim * sizeof(float));
            memcpy(e->v_caches[il] + (size_t)pos * kv_dim, vcur, kv_dim * sizeof(float));

            float attn_pre[4096];
            const float kq_scale = 1.0f / sqrtf((float)hd);
            const uint32_t kv_group = nh / nkv;
            #pragma omp parallel for schedule(static)
            for (uint32_t h = 0; h < nh; ++h) {
                uint32_t kvh = h / kv_group;
                const float *qh = q + h * hd;
                float *scores = (float *)alloca((size_t)(pos + 1) * sizeof(float));
                float max_s = -1e30f;
                for (int t = 0; t <= pos; ++t) {
                    const float *kt = e->k_caches[il] + (size_t)t * kv_dim + kvh * hd;
                    float s = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) s += qh[d] * kt[d];
                    s *= kq_scale;
                    scores[t] = s;
                    if (s > max_s) max_s = s;
                }
                double sum_e = 0.0;
                for (int t = 0; t <= pos; ++t) {
                    scores[t] = expf(scores[t] - max_s);
                    sum_e += scores[t];
                }
                float inv_sum = (float)(1.0 / sum_e);
                float *out_h = attn_pre + h * hd;
                memset(out_h, 0, hd * sizeof(float));
                for (int t = 0; t <= pos; ++t) {
                    float w = scores[t] * inv_sum;
                    const float *vt = e->v_caches[il] + (size_t)t * kv_dim + kvh * hd;
                    for (uint32_t d = 0; d < hd; ++d) out_h[d] += w * vt[d];
                }
                for (uint32_t d = 0; d < hd; ++d) out_h[d] *= q4_sigmoid(gate[h * hd + d]);
            }
            q4_mat_vec(&l->attn_output, attn_pre, block_out);
        } else {
            // Gated DeltaNet
            float qkvz[12288], ba[64];
            q4_mat_vec(&l->attn_qkv_gate, cur, qkvz);
            q4_mat_vec(&l->ssm_beta_alpha, cur, ba);

            const uint32_t hd = m->ssm_state_size; // 128
            const uint32_t nk = m->ssm_group_count; // 16
            const uint32_t nv = m->ssm_time_step_rank; // 32
            const uint32_t key_dim = nk * hd; // 2048
            const uint32_t val_dim = nv * hd; // 4096
            const uint32_t conv_ch = 2 * key_dim + val_dim; // 8192
            const float *qkv_raw = qkvz;
            const float *z_raw   = qkvz + conv_ch;

            // Conv1d (kern=4, hist=3) + SiLU
            const uint32_t kern = m->ssm_conv_kernel;
            const uint32_t hist = kern - 1;
            const float *cw = (const float *)l->ssm_conv1d.data; // [kern, conv_ch]
            float *cs_buf = e->conv_states[il];
            float qkv_conv[8192];
            for (uint32_t c = 0; c < conv_ch; ++c) {
                float *ch = cs_buf + (size_t)c * hist;
                float acc = 0.0f;
                for (uint32_t k = 0; k < hist; ++k) acc += cw[(size_t)c * kern + k] * ch[k];
                acc += cw[(size_t)c * kern + hist] * qkv_raw[c];
                if (hist > 1) memmove(ch, ch + 1, (hist - 1) * sizeof(float));
                ch[hist - 1] = qkv_raw[c];
                qkv_conv[c] = q4_silu(acc);
            }

            // L2 norm on Q and K heads
            float *qc = qkv_conv;
            float *kc = qkv_conv + key_dim;
            float *vc = qkv_conv + 2 * key_dim;
            for (uint32_t h = 0; h < nk; ++h) {
                double sq = 0.0, sk = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    sq += (double)qc[h * hd + d] * qc[h * hd + d];
                    sk += (double)kc[h * hd + d] * kc[h * hd + d];
                }
                float iq = 1.0f / sqrtf((float)sq + m->rms_norm_eps);
                float ik = 1.0f / sqrtf((float)sk + m->rms_norm_eps);
                for (uint32_t d = 0; d < hd; ++d) { qc[h * hd + d] *= iq; kc[h * hd + d] *= ik; }
            }

            const float *ssm_a = (const float *)l->ssm_a.data;
            const float *dt_b  = (const float *)l->ssm_dt_bias.data;
            const float *sn_w  = (const float *)l->ssm_norm.data;
            const float q_scale = 1.0f / sqrtf((float)hd);
            float out_v[4096];

            #pragma omp parallel for schedule(static)
            for (uint32_t h = 0; h < nv; ++h) {
                uint32_t kh = h % nk;
                const float *qh = qc + kh * hd;
                const float *kh_p = kc + kh * hd;
                const float *vh = vc + h * hd;
                float beta = q4_sigmoid(ba[h]);
                float alpha_sp = log1pf(expf(ba[nv + h] + dt_b[h]));
                float decay = expf(alpha_sp * ssm_a[h]);
                float *S = e->ssm_states[il] + (size_t)h * hd * hd;

                // S = decay * S; kv_mem = S^T @ k; delta = beta * (v - kv_mem); S += k * delta^T; out = S^T @ q
                float kv_mem[128], delta[128], oh[128];
                for (uint32_t j = 0; j < hd; ++j) {
                    double acc = 0.0;
                    for (uint32_t i = 0; i < hd; ++i) {
                        S[i * hd + j] *= decay;
                        acc += (double)S[i * hd + j] * (double)kh_p[i];
                    }
                    kv_mem[j] = (float)acc;
                    delta[j] = beta * (vh[j] - kv_mem[j]);
                }
                for (uint32_t i = 0; i < hd; ++i) {
                    float ki = kh_p[i];
                    for (uint32_t j = 0; j < hd; ++j) S[i * hd + j] += ki * delta[j];
                }
                for (uint32_t j = 0; j < hd; ++j) {
                    double acc = 0.0;
                    for (uint32_t i = 0; i < hd; ++i) acc += (double)S[i * hd + j] * (double)(qh[i] * q_scale);
                    oh[j] = (float)acc;
                }
                q4_rms_norm(oh, sn_w, out_v + h * hd, (int)hd, m->rms_norm_eps);
                for (uint32_t j = 0; j < hd; ++j) out_v[h * hd + j] *= q4_sigmoid(z_raw[h * hd + j]);
            }
            q4_mat_vec(&l->ssm_out, out_v, block_out);
        }

        hc_combine_op(hc, n_embd, e->res_hc, block_out, inject);

        // FFN (MoE + Shared Expert)
        hc_mix_op(m, e->res_hc, &l->hc_ffn_norm, &l->hc_ffn_down_inject, &l->hc_ffn_up, cur, inject);

        float r_logits[256];
        q4_mat_vec(&l->ffn_gate_inp, cur, r_logits);
        float max_r = -1e30f;
        for (uint32_t ex = 0; ex < m->expert_count; ++ex) if (r_logits[ex] > max_r) max_r = r_logits[ex];
        double sum_r = 0.0;
        for (uint32_t ex = 0; ex < m->expert_count; ++ex) { r_logits[ex] = expf(r_logits[ex] - max_r); sum_r += r_logits[ex]; }
        float inv_sr = (float)(1.0 / sum_r);
        for (uint32_t ex = 0; ex < m->expert_count; ++ex) r_logits[ex] *= inv_sr;

        uint32_t top_idx[16];
        float top_w[16], sum_tw = 0.0f;
        for (uint32_t k = 0; k < m->expert_used_count; ++k) {
            uint32_t best = 0; float best_v = -1.0f;
            for (uint32_t ex = 0; ex < m->expert_count; ++ex) {
                if (r_logits[ex] > best_v) { best_v = r_logits[ex]; best = ex; }
            }
            top_idx[k] = best;
            top_w[k] = best_v;
            sum_tw += best_v;
            r_logits[best] = -2.0f;
        }
        for (uint32_t k = 0; k < m->expert_used_count; ++k) top_w[k] /= sum_tw;

        memset(block_out, 0, n_embd * sizeof(float));
        const uint32_t inter = m->expert_ffn_len;
        const size_t g_exp_sz = ggml_row_size((ggml_type_t)l->ffn_gate_exps.info.type, n_embd) * inter;
        const size_t u_exp_sz = ggml_row_size((ggml_type_t)l->ffn_up_exps.info.type, n_embd) * inter;
        const size_t d_exp_sz = ggml_row_size((ggml_type_t)l->ffn_down_exps.info.type, inter) * n_embd;

        for (uint32_t k = 0; k < m->expert_used_count; ++k) {
            uint32_t ex = top_idx[k];
            float eg[512], eu[512], ed[2048];
            q4_mat_vec_slice(l->ffn_gate_exps.data + (size_t)ex * g_exp_sz, (ggml_type_t)l->ffn_gate_exps.info.type, n_embd, inter, cur, eg);
            q4_mat_vec_slice(l->ffn_up_exps.data   + (size_t)ex * u_exp_sz, (ggml_type_t)l->ffn_up_exps.info.type,   n_embd, inter, cur, eu);
            for (uint32_t j = 0; j < inter; ++j) eg[j] = q4_silu(eg[j]) * eu[j];
            q4_mat_vec_slice(l->ffn_down_exps.data + (size_t)ex * d_exp_sz, (ggml_type_t)l->ffn_down_exps.info.type, inter, n_embd, eg, ed);
            for (uint32_t j = 0; j < n_embd; ++j) block_out[j] += top_w[k] * ed[j];
        }

        // Shared expert
        float sg[512], su[512], sd[2048];
        q4_mat_vec(&l->ffn_gate_shexp, cur, sg);
        q4_mat_vec(&l->ffn_up_shexp,   cur, su);
        for (uint32_t j = 0; j < inter; ++j) sg[j] = q4_silu(sg[j]) * su[j];
        q4_mat_vec(&l->ffn_down_shexp, sg, sd);
        const float *sh_gw = (const float *)l->ffn_gate_inp_shexp.data;
        double sdot = 0.0;
        for (uint32_t j = 0; j < n_embd; ++j) sdot += (double)sh_gw[j] * (double)cur[j];
        float sh_gate = q4_sigmoid((float)sdot);
        for (uint32_t j = 0; j < n_embd; ++j) block_out[j] += sh_gate * sd[j];

        hc_combine_op(hc, n_embd, e->res_hc, block_out, inject);
    }

    // Output HC mix + output projection
    hc_mix_op(m, e->res_hc, &m->output_hc_norm, &m->output_hc_down, &m->output_hc_up, cur, NULL);
    q4_mat_vec(&m->output_weight, cur, e->logits);
    if (logits_out) memcpy(logits_out, e->logits, m->vocab_size * sizeof(float));

    int32_t best_tok = 0;
    float best_val = -1e30f;
    for (uint32_t v = 0; v < m->vocab_size; ++v) {
        if (e->logits[v] > best_val) { best_val = e->logits[v]; best_tok = (int32_t)v; }
    }
    return best_tok;
}

int qwen4_engine_forward_batch(qwen4_engine_t *e, const int32_t *tokens, int n, int pos0,
                               int32_t *argmax_out, float *logits_out) {
    if (!e || !e->gpu) return -1;
    int max_chunk = qwen4_gpu_max_batch(e->gpu);
    int off = 0;
    while (off < n) {
        int chunk = n - off;
        if (chunk > max_chunk) chunk = max_chunk;
        q4_suf_record_batch(e, tokens + off, chunk, pos0 + off);
        int rc = qwen4_gpu_forward_batch(
            e->gpu, tokens + off, chunk, pos0 + off,
            argmax_out ? argmax_out + off : NULL,
            logits_out ? logits_out + (size_t)off * e->m->vocab_size : NULL
        );
        if (rc != 0) return rc;
        off += chunk;
    }
    return 0;
}

int32_t qwen4_engine_prefill(qwen4_engine_t *e, const int32_t *tokens, int n, int pos0) {
    if (!e || !tokens || n <= 0) return -1;
    if (n == 1) return qwen4_engine_forward_token(e, tokens[0], pos0, NULL);
    // Intermediate prompt positions only need trunk state.  A batched forward with no
    // argmax/logit sink skips the full-vocabulary LM-head projection entirely; only the
    // final prompt token runs it (that projection supplies the next greedy token).
    int rc = qwen4_engine_forward_batch(e, tokens, n - 1, pos0, NULL, NULL);
    if (rc != 0) return -1;
    return qwen4_engine_forward_token(e, tokens[n - 1], pos0 + n - 1, NULL);
}

int qwen4_engine_rollback(qwen4_engine_t *e, int n_keep) {
    if (!e || !e->gpu) return -1;
    return qwen4_gpu_rollback(e->gpu, n_keep);
}

void qwen4_engine_clear_draft(qwen4_engine_t *e) {
    if (!e) return;
    e->pending_draft = -1;
    e->pending_draft_pos = -1;
}

int qwen4_engine_spec_step(qwen4_engine_t *e, int32_t curr_token, int pos,
                           int32_t *emitted_out, int *drafted_inc, int *accepted_inc) {
    if (!e || !e->gpu) return -1;
    static int prof_on = -1;
    if (prof_on < 0) prof_on = (getenv("QWEN4_PROF") && strcmp(getenv("QWEN4_PROF"), "1") == 0) ? 1 : 0;
    static float mtp_tau = -1.0f;
    if (mtp_tau < 0.0f) {
        const char *tv = getenv("TUFF_QWEN4_MTP_TAU");
        mtp_tau = (tv && tv[0]) ? (float)atof(tv) : 0.25f;
    }
    static double t_batch = 0, t_mtp = 0, t_rb = 0;
    static int n_steps = 0;

    // H29: Hierarchical prompt-seeded suffix/n-gram lookup (zero GPU/CPU cost on miss).
    // When a suffix match proposes >=2 drafts (or MTP has no confident draft), verify
    // [curr_token, d0..d_{k-1}] in a single forward_batch call with exact greedy verification.
    if (q4_suffix_enabled()) {
        int32_t suf_draft[Q4_SUF_MAX_CAP];
        int suf_max = q4_suffix_max_draft();
        int has_mtp = qwen4_gpu_has_mtp(e->gpu);
        int mtp_ok = (has_mtp && e->pending_draft >= 0 && e->pending_draft_pos == pos);
        int n_suf = q4_suf_propose(e, curr_token, pos, suf_draft, suf_max,
                                   mtp_ok ? q4_suffix_override_min() : q4_suffix_min_n());
        if (n_suf >= 2 || (n_suf == 1 && !mtp_ok)) {
            int32_t toks[Q4_SUF_MAX_CAP + 1];
            int32_t am[Q4_SUF_MAX_CAP + 1];
            toks[0] = curr_token;
            for (int i = 0; i < n_suf; ++i) { toks[i + 1] = suf_draft[i]; am[i + 1] = -1; }
            am[0] = -1;
            double tb0 = prof_on ? omp_get_wtime() : 0.0;
            int rc = qwen4_gpu_forward_batch(e->gpu, toks, 1 + n_suf, pos, am, NULL);
            if (rc == 0) {
                if (prof_on) t_batch += (omp_get_wtime() - tb0) * 1000.0;
                int acc = 0;
                while (acc < n_suf && am[acc] == suf_draft[acc]) acc++;
                if (acc < n_suf) {
                    double tr0 = prof_on ? omp_get_wtime() : 0.0;
                    qwen4_gpu_rollback(e->gpu, 1 + acc);
                    if (prof_on) t_rb += (omp_get_wtime() - tr0) * 1000.0;
                }
                q4_suf_record_one(e, curr_token, pos);
                for (int i = 0; i < acc; ++i) q4_suf_record_one(e, suf_draft[i], pos + 1 + i);
                for (int i = 0; i <= acc; ++i) emitted_out[i] = am[i];
                *drafted_inc += n_suf;
                *accepted_inc += acc;
                e->suf_steps++;
                e->suf_drafted += (uint64_t)n_suf;
                e->suf_accepted += (uint64_t)acc;
                if (has_mtp) {
                    double tm0 = prof_on ? omp_get_wtime() : 0.0;
                    float p1 = 1.0f;
                    int32_t d = qwen4_gpu_mtp_draft(e->gpu, am[acc], pos + acc, acc, &p1);
                    if (prof_on) t_mtp += (omp_get_wtime() - tm0) * 1000.0;
                    if (p1 >= mtp_tau) {
                        e->pending_draft = d;
                        e->pending_draft_pos = pos + acc + 1;
                    } else {
                        e->pending_draft = -1;
                    }
                } else {
                    e->pending_draft = -1;
                }
                if (prof_on && (++n_steps % 16 == 0)) {
                    fprintf(stderr, "[MTP/SUF PROF %d steps] batch=%.2f ms mtp=%.2f ms rb=%.2f ms | suf=%llu (%llu/%llu)\n",
                            n_steps, t_batch / n_steps, t_mtp / n_steps, t_rb / n_steps,
                            (unsigned long long)e->suf_steps,
                            (unsigned long long)e->suf_accepted,
                            (unsigned long long)e->suf_drafted);
                }
                return 1 + acc;
            }
        }
    }

    if (!qwen4_gpu_has_mtp(e->gpu) || e->pending_draft < 0 || e->pending_draft_pos != pos) {
        q4_suf_record_one(e, curr_token, pos);
        int32_t next0 = qwen4_gpu_forward_token(e->gpu, curr_token, pos, NULL);
        emitted_out[0] = next0;
        if (qwen4_gpu_has_mtp(e->gpu)) {
            double t0 = prof_on ? omp_get_wtime() : 0.0;
            float p1 = 1.0f;
            int32_t d = qwen4_gpu_mtp_draft(e->gpu, next0, pos, 0, &p1);
            if (prof_on) t_mtp += (omp_get_wtime() - t0) * 1000.0;
            if (p1 >= mtp_tau) {
                e->pending_draft = d;
                e->pending_draft_pos = pos + 1;
            } else {
                e->pending_draft = -1;
            }
        }
        return 1;
    }

    int32_t toks[2] = { curr_token, e->pending_draft };
    int32_t am[2]   = { -1, -1 };
    double tb0 = prof_on ? omp_get_wtime() : 0.0;
    qwen4_gpu_forward_batch(e->gpu, toks, 2, pos, am, NULL);
    if (prof_on) t_batch += (omp_get_wtime() - tb0) * 1000.0;
    (*drafted_inc)++;

    q4_suf_record_one(e, curr_token, pos);
    if (am[0] == e->pending_draft) {
        q4_suf_record_one(e, e->pending_draft, pos + 1);
        (*accepted_inc)++;
        emitted_out[0] = am[0];
        emitted_out[1] = am[1];
        double tm0 = prof_on ? omp_get_wtime() : 0.0;
        float p1 = 1.0f;
        int32_t d = qwen4_gpu_mtp_draft(e->gpu, am[1], pos + 1, 1, &p1);
        if (prof_on) t_mtp += (omp_get_wtime() - tm0) * 1000.0;
        if (p1 >= mtp_tau) {
            e->pending_draft = d;
            e->pending_draft_pos = pos + 2;
        } else {
            e->pending_draft = -1;
        }
        if (prof_on && (++n_steps % 16 == 0)) {
            fprintf(stderr, "[MTP PROF %d steps] batch2=%.2f ms mtp=%.2f ms rb=%.2f ms\n",
                    n_steps, t_batch / n_steps, t_mtp / n_steps, t_rb / n_steps);
        }
        return 2;
    }

    double tr0 = prof_on ? omp_get_wtime() : 0.0;
    qwen4_gpu_rollback(e->gpu, 1);
    if (prof_on) t_rb += (omp_get_wtime() - tr0) * 1000.0;
    emitted_out[0] = am[0];
    double tm0 = prof_on ? omp_get_wtime() : 0.0;
    float p1 = 1.0f;
    int32_t d = qwen4_gpu_mtp_draft(e->gpu, am[0], pos, 0, &p1);
    if (prof_on) t_mtp += (omp_get_wtime() - tm0) * 1000.0;
    if (p1 >= mtp_tau) {
        e->pending_draft = d;
        e->pending_draft_pos = pos + 1;
    } else {
        e->pending_draft = -1;
    }
    if (prof_on && (++n_steps % 16 == 0)) {
        fprintf(stderr, "[MTP PROF %d steps] batch2=%.2f ms mtp=%.2f ms rb=%.2f ms\n",
                n_steps, t_batch / n_steps, t_mtp / n_steps, t_rb / n_steps);
    }
    return 1;
}
