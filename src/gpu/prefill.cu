#include "state.h"
#include "dflash.h"
#include "tuff_prefill_gemm.h"
#include "tuff_prefill_moe.h"
#include "tuff_moe_router.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double prefill_prof_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

#define PREFILL_MIX_SUB 256

// ---------------------------------------------------------------------------
// Qwen3.6-35B-A3B Chunked Prefill Kernels & Orchestration
// ---------------------------------------------------------------------------

__global__ void prefill_rms_norm_kernel(
        float * __restrict__ dst,
        const float * __restrict__ src,
        const float * __restrict__ w,
        int dim,
        float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;

    const float * __restrict__ sx = src + (size_t)t * dim;
    float * __restrict__ dx = dst + (size_t)t * dim;

    __shared__ float s_warp_sum[8];
    __shared__ float s_scale;

    float local_sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = sx[i];
        local_sum += v * v;
    }
    local_sum = warp_reduce_sum_f(local_sum);
    if (lane_id == 0) s_warp_sum[warp_id] = local_sum;
    __syncthreads();

    if (warp_id == 0) {
        float sum8 = (lane_id < 8) ? s_warp_sum[lane_id] : 0.0f;
        sum8 = warp_reduce_sum_f(sum8);
        if (lane_id == 0) s_scale = rsqrtf(sum8 / (float)dim + eps);
    }
    __syncthreads();

    const float scale = s_scale;
    for (int i = tid; i < dim; i += blockDim.x) {
        dx[i] = sx[i] * scale * w[i];
    }
}

__global__ void prefill_add1_kernel(
        float * __restrict__ dst,
        const float * __restrict__ a,
        int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        dst[i] += a[i];
    }
}

__global__ void prefill_add2_kernel(
        float * __restrict__ dst,
        const float * __restrict__ a,
        const float * __restrict__ b,
        int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        dst[i] += a[i] + b[i];
    }
}

__global__ void prefill_swiglu_kernel(
        float * __restrict__ act,
        const float * __restrict__ gate,
        const float * __restrict__ up,
        int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        const float silu_g = g / (1.0f + expf(-g));
        act[i] = silu_g * up[i];
    }
}

__global__ void prefill_scale_shexp_kernel(
        float * __restrict__ out,
        const float * __restrict__ ginp,
        int c,
        int dim) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < c && i < dim) {
        const float g = 1.0f / (1.0f + expf(-ginp[t]));
        out[(size_t)t * dim + i] *= g;
    }
}

// Causal Conv1D + SiLU over `c` sequential tokens in one launch.
// `conv_state` is [conv_kernel, qkv_dim]; `qkv` is [c, qkv_dim] overwritten in-place.
__global__ void prefill_delta_conv_kernel(
        float * __restrict__ conv_state,
        float * __restrict__ qkv,
        const float * __restrict__ w,
        int c,
        int qkv_dim,
        int conv_kernel) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= qkv_dim) return;

    float s[8];
    float wc[8];
    for (int k = 0; k < conv_kernel; ++k) {
        s[k] = conv_state[(size_t)k * qkv_dim + ch];
        wc[k] = w[(size_t)ch * conv_kernel + k];
    }

    for (int t = 0; t < c; ++t) {
        const float xin = qkv[(size_t)t * qkv_dim + ch];
        for (int k = 0; k < conv_kernel - 1; ++k) {
            s[k] = s[k + 1];
        }
        s[conv_kernel - 1] = xin;

        float sum = 0.0f;
        for (int k = 0; k < conv_kernel; ++k) {
            sum += s[k] * wc[k];
        }
        qkv[(size_t)t * qkv_dim + ch] = sum / (1.0f + expf(-sum));
    }

    for (int k = 0; k < conv_kernel; ++k) {
        conv_state[(size_t)k * qkv_dim + ch] = s[k];
    }
}

// Register-resident chunked DeltaNet recurrence:
// 128 CTAs (32 heads x 4 V-tiles of 32 rows), 128 threads/CTA (4 threads per V-row),
// 32 floats/thread (8 x float4) in registers. Loads S[h] once, loops t = 0..c-1, stores S[h] once.
__launch_bounds__(128, 4)
__global__ void prefill_delta_recurrence_kernel(
        float * __restrict__ S_all,            // [n_v_heads][128][128]
        const float * __restrict__ qkv_conv,   // [c, qkv_dim]
        const float * __restrict__ beta_raw,   // [c, n_v_heads]
        const float * __restrict__ alpha_raw,  // [c, n_v_heads]
        const float * __restrict__ dt_bias,    // [n_v_heads]
        const float * __restrict__ ssm_a,      // [n_v_heads]
        float * __restrict__ dnet_out,         // [c, n_v_heads, 128]
        float scale_q,
        float eps,
        int c,
        int n_k_heads,
        int n_v_heads,
        int head_k_dim,
        int head_v_dim,
        int key_dim,
        int qkv_dim) {
    const int h = blockIdx.x >> 2;
    const int v_blk = blockIdx.x & 3;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int hk = h % n_k_heads;
    const int v_local = tid >> 2;               // 0..31
    const int k_grp = tid & 3;                  // 0..3
    const int v_row = v_blk * 32 + v_local;

    __shared__ float s_kh[128];
    __shared__ float s_qs[128];
    __shared__ float s_vh[32];
    __shared__ float s_warp_q[4];
    __shared__ float s_warp_k[4];
    __shared__ float s_scale_q;
    __shared__ float s_scale_k;
    __shared__ float s_beta;
    __shared__ float s_dcy;

    float * __restrict__ row = S_all + (((size_t)h * head_v_dim + v_row) * head_k_dim);
    float4 * __restrict__ row4 = reinterpret_cast<float4*>(row);

    float4 S_reg[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        S_reg[m] = row4[k_grp + m * 4];
    }

    const float dtb_h = dt_bias[h];
    const float ssma_h = ssm_a[h];
    const float4 * __restrict__ kh4 = reinterpret_cast<const float4*>(s_kh);
    const float4 * __restrict__ qs4 = reinterpret_cast<const float4*>(s_qs);

    for (int t = 0; t < c; ++t) {
        const float * __restrict__ qkv_t = qkv_conv + (size_t)t * qkv_dim;
        const float * __restrict__ q_raw = qkv_t + (size_t)hk * head_k_dim;
        const float * __restrict__ k_raw = qkv_t + (size_t)key_dim + (size_t)hk * head_k_dim;
        const float * __restrict__ v_raw = qkv_t + (size_t)2 * key_dim + (size_t)h * head_v_dim;

        const float qi = q_raw[tid];
        const float ki = k_raw[tid];
        float sq_q = qi * qi;
        float sq_k = ki * ki;

        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            sq_q += __shfl_down_sync(0xffffffff, sq_q, mask);
            sq_k += __shfl_down_sync(0xffffffff, sq_k, mask);
        }
        if (lane_id == 0) {
            s_warp_q[warp_id] = sq_q;
            s_warp_k[warp_id] = sq_k;
        }
        if (tid < 32) {
            s_vh[tid] = v_raw[v_blk * 32 + tid];
        }
        __syncthreads();

        if (tid == 0) {
            const float sum_q = s_warp_q[0] + s_warp_q[1] + s_warp_q[2] + s_warp_q[3];
            const float sum_k = s_warp_k[0] + s_warp_k[1] + s_warp_k[2] + s_warp_k[3];
            s_scale_q = rsqrtf(sum_q + eps) * scale_q;
            s_scale_k = rsqrtf(sum_k + eps);

            const float br = beta_raw[(size_t)t * n_v_heads + h];
            const float ar = alpha_raw[(size_t)t * n_v_heads + h];
            s_beta = 1.0f / (1.0f + expf(-br));
            const float ab = ar + dtb_h;
            const float softp = (ab > 20.0f) ? ab : logf(1.0f + expf(ab));
            s_dcy = expf(softp * ssma_h);
        }
        __syncthreads();

        s_qs[tid] = qi * s_scale_q;
        s_kh[tid] = ki * s_scale_k;
        __syncthreads();

        const float dcy = s_dcy;
        const float bv = s_beta;

        float sk_part = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float4 k4 = kh4[k_grp + m * 4];
            sk_part += S_reg[m].x * k4.x + S_reg[m].y * k4.y + S_reg[m].z * k4.z + S_reg[m].w * k4.w;
        }
        sk_part += __shfl_xor_sync(0xffffffff, sk_part, 1, 32);
        sk_part += __shfl_xor_sync(0xffffffff, sk_part, 2, 32);

        const float sk = sk_part * dcy;
        const float d_val = (s_vh[v_local] - sk) * bv;

        float oh_part = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float4 k4 = kh4[k_grp + m * 4];
            const float4 q4 = qs4[k_grp + m * 4];
            S_reg[m].x = S_reg[m].x * dcy + d_val * k4.x;
            S_reg[m].y = S_reg[m].y * dcy + d_val * k4.y;
            S_reg[m].z = S_reg[m].z * dcy + d_val * k4.z;
            S_reg[m].w = S_reg[m].w * dcy + d_val * k4.w;
            oh_part += S_reg[m].x * q4.x + S_reg[m].y * q4.y + S_reg[m].z * q4.z + S_reg[m].w * q4.w;
        }
        oh_part += __shfl_xor_sync(0xffffffff, oh_part, 1, 32);
        oh_part += __shfl_xor_sync(0xffffffff, oh_part, 2, 32);

        if (k_grp == 0) {
            dnet_out[((size_t)t * n_v_heads + h) * head_v_dim + v_row] = oh_part;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        row4[k_grp + m * 4] = S_reg[m];
    }
}

// Per-head RMSNorm + SiLU(z) gating over [c, n_v_heads, head_v_dim].
__global__ void prefill_delta_norm_gate_kernel(
        float * __restrict__ gated,
        const float * __restrict__ dnet_out,
        const float * __restrict__ z,
        const float * __restrict__ ssm_norm_w,
        int n_v_heads,
        int head_v_dim,
        float eps) {
    const int t = blockIdx.x / n_v_heads;
    const int h = blockIdx.x % n_v_heads;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const size_t off = ((size_t)t * n_v_heads + h) * head_v_dim;
    const float val = (tid < head_v_dim) ? dnet_out[off + tid] : 0.0f;
    float sq = val * val;

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq += __shfl_down_sync(0xffffffff, sq, mask);
    }

    __shared__ float s_warp[4];
    __shared__ float s_scale;
    if (lane_id == 0) s_warp[warp_id] = sq;
    __syncthreads();

    if (tid == 0) {
        const float sum = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        s_scale = rsqrtf(sum / (float)head_v_dim + eps);
    }
    __syncthreads();

    if (tid < head_v_dim) {
        const float zi = z[off + tid];
        const float silu_z = zi / (1.0f + expf(-zi));
        gated[off + tid] = (val * s_scale * ssm_norm_w[tid]) * silu_z;
    }
}

// Batched Q/Gate split + Q/K RMSNorm + interleaved mRoPE across `c` tokens.
__global__ void prefill_qk_split_norm_rope_kernel(
        float * __restrict__ q_out,         // [c, n_head, head_dim]
        float * __restrict__ gate_out,      // [c, n_head, head_dim]
        const float * __restrict__ q_full,  // [c, n_head, 2, head_dim]
        const float * __restrict__ q_norm_w,
        int n_head,
        float *k_out,                       // [c, n_head_kv, head_dim]
        const float *k_in,                  // [c, n_head_kv, head_dim]
        const float * __restrict__ k_norm_w,
        int n_head_kv,
        int head_dim,
        float eps,
        int n_rot,
        int pos0,
        uint32_t s0,
        uint32_t s1,
        uint32_t s2,
        uint32_t s3,
        float freq_base) {
    const int total_heads = n_head + n_head_kv;
    const int t = blockIdx.x / total_heads;
    const int b = blockIdx.x % total_heads;
    const int tid = threadIdx.x;
    const bool is_q = (b < n_head);
    const int h = is_q ? b : (b - n_head);

    const float * __restrict__ norm_w = is_q ? q_norm_w : k_norm_w;
    float * __restrict__ out_ptr;
    float val = 0.0f;

    if (is_q) {
        const float * __restrict__ in_ptr = q_full + ((size_t)t * n_head + h) * (2 * head_dim);
        out_ptr = q_out + ((size_t)t * n_head + h) * head_dim;
        if (tid < head_dim) {
            val = in_ptr[tid];
            gate_out[((size_t)t * n_head + h) * head_dim + tid] = in_ptr[head_dim + tid];
        }
    } else {
        const float * __restrict__ in_ptr = k_in + ((size_t)t * n_head_kv + h) * head_dim;
        out_ptr = k_out + ((size_t)t * n_head_kv + h) * head_dim;
        if (tid < head_dim) {
            val = in_ptr[tid];
        }
    }

    __shared__ float s_sum[256];
    s_sum[tid] = (tid < head_dim) ? (val * val) : 0.0f;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }

    const float scale = rsqrtf(s_sum[0] / (float)head_dim + eps);
    __syncthreads();

    __shared__ float s_buf[256];
    s_buf[tid] = (tid < head_dim) ? (val * scale * norm_w[tid]) : 0.0f;

    __shared__ float cos_cache[128];
    __shared__ float sin_cache[128];

    const int half_rot = n_rot / 2;
    const int sect_dims = (int)(s0 + s1 + s2 + s3);
    const float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    const int tok_pos = pos0 + t;

    if (tid == 0) {
        float theta_t = (float)tok_pos;
        float theta_h = (float)tok_pos;
        float theta_w = (float)tok_pos;
        float theta_e = 0.0f;
        for (int p = 0; p < half_rot; ++p) {
            const int sector = p % sect_dims;
            float theta;
            if (sector % 3 == 1 && sector < 3 * (int)s1) {
                theta = theta_h;
            } else if (sector % 3 == 2 && sector < 3 * (int)s2) {
                theta = theta_w;
            } else if (sector % 3 == 0 && sector < 3 * (int)s0) {
                theta = theta_t;
            } else {
                theta = theta_e;
            }
            cos_cache[p] = cosf(theta);
            sin_cache[p] = sinf(theta);
            theta_t *= theta_scale;
            theta_h *= theta_scale;
            theta_w *= theta_scale;
            theta_e *= theta_scale;
        }
    }
    __syncthreads();

    if (tid < half_rot) {
        const float c_val = cos_cache[tid];
        const float s_val = sin_cache[tid];
        const float x0 = s_buf[tid];
        const float x1 = s_buf[tid + half_rot];
        s_buf[tid]            = x0 * c_val - x1 * s_val;
        s_buf[tid + half_rot] = x0 * s_val + x1 * c_val;
    }
    __syncthreads();

    if (tid < head_dim) {
        out_ptr[tid] = s_buf[tid];
    }
}

// Write `c` tokens of K and V into `g_dk_cache` / `g_dv_cache` matching `g_kv_quant_mode`.
template <int KV_QUANT>
__global__ void prefill_kv_write_kernel(
        void * __restrict__ k_cache,
        void * __restrict__ v_cache,
        const float * __restrict__ k_in,  // [c, n_head_kv, head_dim]
        const float * __restrict__ v_in,  // [c, n_head_kv, head_dim]
        int n_head_kv,
        int max_seq,
        int head_dim,
        int attn_layer_idx,
        int pos0) {
    const int t = blockIdx.x / n_head_kv;
    const int kv_h = blockIdx.x % n_head_kv;
    const int tid = threadIdx.x;
    if (tid >= head_dim) return;

    const int tok_pos = pos0 + t;
    const float k_val = k_in[((size_t)t * n_head_kv + kv_h) * head_dim + tid];
    const float v_val = v_in[((size_t)t * n_head_kv + kv_h) * head_dim + tid];

    if (KV_QUANT == KV_QUANT_Q8_0) {
        const int n_blocks_per_head = head_dim / 32;
        const size_t layer_stride_q8 = (size_t)n_head_kv * max_seq * n_blocks_per_head;
        const size_t kv_stride_q8 = (size_t)max_seq * n_blocks_per_head;
        block_q8_0 * __restrict__ kc_q8 = (block_q8_0*)k_cache + (size_t)attn_layer_idx * layer_stride_q8 + (size_t)kv_h * kv_stride_q8;
        block_q8_0 * __restrict__ vc_q8 = (block_q8_0*)v_cache + (size_t)attn_layer_idx * layer_stride_q8 + (size_t)kv_h * kv_stride_q8;

        const int warp_id = tid >> 5;
        const int lane_id = tid & 31;
        float k_amax = fabsf(k_val);
        float v_amax = fabsf(v_val);
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffff, k_amax, mask, 32));
            v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffff, v_amax, mask, 32));
        }
        const float d_k = k_amax / 127.0f;
        const float d_v = v_amax / 127.0f;
        const int8_t q_k = (k_amax == 0.0f) ? 0 : (int8_t)roundf(k_val / d_k);
        const int8_t q_v = (v_amax == 0.0f) ? 0 : (int8_t)roundf(v_val / d_v);

        block_q8_0 *k_dst = kc_q8 + (size_t)tok_pos * n_blocks_per_head + warp_id;
        block_q8_0 *v_dst = vc_q8 + (size_t)tok_pos * n_blocks_per_head + warp_id;
        k_dst->qs[lane_id] = q_k;
        v_dst->qs[lane_id] = q_v;
        if (lane_id == 0) {
            k_dst->d = __half_as_ushort(__float2half(d_k));
            v_dst->d = __half_as_ushort(__float2half(d_v));
        }
    } else {
        const size_t layer_stride = (size_t)n_head_kv * max_seq * head_dim;
        const size_t kv_stride = (size_t)max_seq * head_dim;
        float * __restrict__ kc = (float*)k_cache + (size_t)attn_layer_idx * layer_stride + (size_t)kv_h * kv_stride;
        float * __restrict__ vc = (float*)v_cache + (size_t)attn_layer_idx * layer_stride + (size_t)kv_h * kv_stride;
        kc[(size_t)tok_pos * head_dim + tid] = k_val;
        vc[(size_t)tok_pos * head_dim + tid] = v_val;
    }
}

// Causal GQA chunked online-softmax FlashAttention with fused sigmoid(gate) epilogue.
// Grid: (ceil(c/2), n_head_kv, ceil(gqa_ratio/GRP_G)) -> 4x more CTAs & 4x fewer registers/CTA.
template <int HEAD_DIM, int KV_QUANT>
__launch_bounds__(HEAD_DIM, 2)
__global__ void prefill_gqa_attn_kernel(
        const void * __restrict__ k_cache,
        const void * __restrict__ v_cache,
        const float * __restrict__ q,       // [c, n_head, HEAD_DIM]
        const float * __restrict__ gate,    // [c, n_head, HEAD_DIM]
        float * __restrict__ concat_out,    // [c, n_head, HEAD_DIM]
        int c,
        int n_head,
        int n_head_kv,
        int max_seq,
        int attn_layer_idx,
        int pos0,
        float scale) {
    constexpr int TILE_K = 16;
    constexpr int Q_TOKS = 2;
    constexpr int GRP_G = 2;
    constexpr int N_WARPS = HEAD_DIM / 32;

    const int t_base = blockIdx.x * Q_TOKS;
    const int kv_h = blockIdx.y;
    const int g_base = blockIdx.z * GRP_G;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int gqa_ratio = n_head / n_head_kv;
    const int t_active = min(Q_TOKS, c - t_base);
    const int g_cnt = min(GRP_G, gqa_ratio - g_base);
    if (t_active <= 0 || g_cnt <= 0) return;

    const int max_ctx = pos0 + t_base + t_active;

    __shared__ float s_kv[TILE_K][HEAD_DIM];
    __shared__ float s_warp[TILE_K][Q_TOKS * GRP_G][N_WARPS];
    __shared__ float s_score[Q_TOKS * GRP_G][TILE_K];
    __shared__ float s_m[Q_TOKS * GRP_G];
    __shared__ float s_l[Q_TOKS * GRP_G];

    const int n_blocks_per_head = HEAD_DIM / 32;
    const block_q8_0 * __restrict__ kc_q8 = NULL;
    const block_q8_0 * __restrict__ vc_q8 = NULL;
    const float * __restrict__ kc_f32 = NULL;
    const float * __restrict__ vc_f32 = NULL;

    if (KV_QUANT == KV_QUANT_Q8_0) {
        const size_t layer_stride_q8 = (size_t)n_head_kv * max_seq * n_blocks_per_head;
        const size_t kv_stride_q8 = (size_t)max_seq * n_blocks_per_head;
        kc_q8 = (const block_q8_0*)k_cache + (size_t)attn_layer_idx * layer_stride_q8 + (size_t)kv_h * kv_stride_q8;
        vc_q8 = (const block_q8_0*)v_cache + (size_t)attn_layer_idx * layer_stride_q8 + (size_t)kv_h * kv_stride_q8;
    } else {
        const size_t layer_stride = (size_t)n_head_kv * max_seq * HEAD_DIM;
        const size_t kv_stride = (size_t)max_seq * HEAD_DIM;
        kc_f32 = (const float*)k_cache + (size_t)attn_layer_idx * layer_stride + (size_t)kv_h * kv_stride;
        vc_f32 = (const float*)v_cache + (size_t)attn_layer_idx * layer_stride + (size_t)kv_h * kv_stride;
    }

    const int n_q = t_active * g_cnt;
    float q_reg[Q_TOKS * GRP_G];
    float o_reg[Q_TOKS * GRP_G];
    #pragma unroll
    for (int qi = 0; qi < Q_TOKS * GRP_G; ++qi) {
        q_reg[qi] = 0.0f;
        o_reg[qi] = 0.0f;
    }
    for (int tt = 0; tt < t_active; ++tt) {
        for (int g = 0; g < g_cnt; ++g) {
            const int h = kv_h * gqa_ratio + g_base + g;
            q_reg[tt * g_cnt + g] = q[((size_t)(t_base + tt) * n_head + h) * HEAD_DIM + tid] * scale;
        }
    }
    if (tid < n_q) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    for (int k0 = 0; k0 < max_ctx; k0 += TILE_K) {
        const int tile_len = min(TILE_K, max_ctx - k0);

        for (int tau = 0; tau < tile_len; ++tau) {
            const int kp = k0 + tau;
            if (KV_QUANT == KV_QUANT_Q8_0) {
                const block_q8_0 *kb = kc_q8 + (size_t)kp * n_blocks_per_head + warp_id;
                s_kv[tau][tid] = (float)kb->qs[lane_id] * __half2float(__ushort_as_half(kb->d));
            } else {
                s_kv[tau][tid] = kc_f32[(size_t)kp * HEAD_DIM + tid];
            }
        }
        __syncthreads();

        for (int tau = 0; tau < tile_len; ++tau) {
            const float kv = s_kv[tau][tid];
            for (int qi = 0; qi < n_q; ++qi) {
                float d = q_reg[qi] * kv;
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    d += __shfl_down_sync(0xffffffff, d, mask);
                }
                if (lane_id == 0) {
                    s_warp[tau][qi][warp_id] = d;
                }
            }
        }
        __syncthreads();

        if (tid < n_q * tile_len) {
            const int qi = tid / tile_len;
            const int tau = tid % tile_len;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                sum += s_warp[tau][qi][w];
            }
            const int tt = qi / g_cnt;
            const int kp = k0 + tau;
            s_score[qi][tau] = (kp <= pos0 + t_base + tt) ? sum : -1e30f;
        }
        __syncthreads();

        for (int tau = 0; tau < tile_len; ++tau) {
            const int kp = k0 + tau;
            if (KV_QUANT == KV_QUANT_Q8_0) {
                const block_q8_0 *vb = vc_q8 + (size_t)kp * n_blocks_per_head + warp_id;
                s_kv[tau][tid] = (float)vb->qs[lane_id] * __half2float(__ushort_as_half(vb->d));
            } else {
                s_kv[tau][tid] = vc_f32[(size_t)kp * HEAD_DIM + tid];
            }
        }

        if (tid < n_q) {
            const int qi = tid;
            const int tt = qi / g_cnt;
            const int q_pos = pos0 + t_base + tt;
            float tile_max = -1e30f;
            for (int tau = 0; tau < tile_len; ++tau) {
                if (k0 + tau <= q_pos) {
                    tile_max = fmaxf(tile_max, s_score[qi][tau]);
                }
            }
            const float m_prev = s_m[qi];
            const float m_new = fmaxf(m_prev, tile_max);
            const float alpha = (tile_max > -1e29f) ? expf(m_prev - m_new) : 1.0f;
            float l_cur = s_l[qi] * alpha;
            s_l[qi] = alpha;
            s_m[qi] = m_new;

            for (int tau = 0; tau < tile_len; ++tau) {
                if (k0 + tau <= q_pos) {
                    const float p = expf(s_score[qi][tau] - m_new);
                    s_score[qi][tau] = p;
                    l_cur += p;
                } else {
                    s_score[qi][tau] = 0.0f;
                }
            }
            s_warp[0][qi][0] = l_cur;
        }
        __syncthreads();

        for (int qi = 0; qi < n_q; ++qi) {
            o_reg[qi] *= s_l[qi];
            for (int tau = 0; tau < tile_len; ++tau) {
                o_reg[qi] += s_score[qi][tau] * s_kv[tau][tid];
            }
        }
        __syncthreads();

        if (tid < n_q) {
            s_l[tid] = s_warp[0][tid][0];
        }
        __syncthreads();
    }

    for (int tt = 0; tt < t_active; ++tt) {
        for (int g = 0; g < g_cnt; ++g) {
            const int qi = tt * g_cnt + g;
            const int h = kv_h * gqa_ratio + g_base + g;
            const float l_val = s_l[qi];
            float out_val = (l_val > 0.0f) ? (o_reg[qi] / l_val) : 0.0f;
            if (gate) {
                const float gz = gate[((size_t)(t_base + tt) * n_head + h) * HEAD_DIM + tid];
                out_val *= 1.0f / (1.0f + expf(-gz));
            }
            concat_out[((size_t)(t_base + tt) * n_head + h) * HEAD_DIM + tid] = out_val;
        }
    }
}

// ---------------------------------------------------------------------------
// Chunked Prefill Context & Host Orchestration
// ---------------------------------------------------------------------------

struct gpu_prefill_ctx {
    int chunk_cap;
    int sub_cap;
    int dim;
    int n_expert;
    int k_used;
    int ffn_dim;
    int sh_ffn_dim;
    int dflash_on;
    int df_n_taps;

    tuff_prefill_moe_ctx_t *moe_ctx;

    // Pinned host staging
    float *h_embd;      // [chunk_cap, dim]
    float *h_router;    // [chunk_cap, n_expert]
    float *h_df_taps;   // [df_n_taps, chunk_cap, dim] when dflash_on
    float *h_df_stage;  // [56, df_n_taps, dim] when dflash_on
    int   *h_topk_ids;  // [chunk_cap, k_used]
    float *h_topk_w;    // [chunk_cap, k_used]

    // Per-layer MoE descriptor tables
    const void **d_gate_tbl;
    const void **d_up_tbl;
    const void **d_down_tbl;
    const void **h_gate_tbl;
    const void **h_up_tbl;
    const void **h_down_tbl;
    uint8_t     *used_exp;
    int         *hit_slots;

    // Device activation buffers (full-chunk for residual/norm/MoE, micro-sliced sub_cap for mixer/shared-exp)
    float *d_res;       // [chunk_cap, dim]
    float *d_norm;      // [chunk_cap, dim]
    float *d_buf_a;     // [sub_cap, max(qkv_dim, 2*n_head*head_dim, sh_ffn_dim)]
    float *d_buf_b;     // [sub_cap, max(value_dim, 2*n_head_kv*head_dim, sh_ffn_dim)]
    float *d_buf_c;     // [sub_cap, max(value_dim, n_head*head_dim, sh_ffn_dim)]
    float *d_buf_d;     // [sub_cap, max(value_dim, n_head*head_dim)]
    float *d_beta;      // [sub_cap, n_v_heads]
    float *d_alpha;     // [sub_cap, n_v_heads]
    float *d_router;    // [chunk_cap, n_expert]
    float *d_sh_ginp;   // [sub_cap]
    float *d_shexp_out; // [sub_cap, dim]
    float *d_moe_out;   // [chunk_cap, dim]

    cudaStream_t d2h_stream;
    cudaEvent_t  ev_router_ready;
    cudaEvent_t  ev_router_d2h;
    cudaEvent_t  ev_df_tap;
};

static int try_cuda_malloc(void **ptr, size_t bytes) {
    if (bytes == 0) { *ptr = NULL; return 0; }
    cudaError_t err = cudaMalloc(ptr, bytes);
    if (err != cudaSuccess) {
        cudaGetLastError();
        *ptr = NULL;
        return -1;
    }
    return 0;
}

extern "C" void gpu_prefill_ctx_free(gpu_prefill_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->moe_ctx)    tuff_prefill_moe_ctx_free(ctx->moe_ctx);
    if (ctx->h_embd)     gpu_host_free(ctx->h_embd);
    if (ctx->h_router)   gpu_host_free(ctx->h_router);
    if (ctx->h_df_taps)  gpu_host_free(ctx->h_df_taps);
    if (ctx->h_df_stage) gpu_host_free(ctx->h_df_stage);
    free(ctx->h_topk_ids);
    free(ctx->h_topk_w);
    free(ctx->d_gate_tbl);
    free(ctx->d_up_tbl);
    free(ctx->d_down_tbl);
    free(ctx->h_gate_tbl);
    free(ctx->h_up_tbl);
    free(ctx->h_down_tbl);
    free(ctx->used_exp);
    free(ctx->hit_slots);

    if (ctx->d_res)       cudaFree(ctx->d_res);
    if (ctx->d_norm)      cudaFree(ctx->d_norm);
    if (ctx->d_buf_a)     cudaFree(ctx->d_buf_a);
    if (ctx->d_buf_b)     cudaFree(ctx->d_buf_b);
    if (ctx->d_buf_c)     cudaFree(ctx->d_buf_c);
    if (ctx->d_buf_d)     cudaFree(ctx->d_buf_d);
    if (ctx->d_beta)      cudaFree(ctx->d_beta);
    if (ctx->d_alpha)     cudaFree(ctx->d_alpha);
    if (ctx->d_router)    cudaFree(ctx->d_router);
    if (ctx->d_sh_ginp)   cudaFree(ctx->d_sh_ginp);
    if (ctx->d_shexp_out) cudaFree(ctx->d_shexp_out);
    if (ctx->d_moe_out)   cudaFree(ctx->d_moe_out);

    if (ctx->ev_router_ready) cudaEventDestroy(ctx->ev_router_ready);
    if (ctx->ev_router_d2h)   cudaEventDestroy(ctx->ev_router_d2h);
    if (ctx->ev_df_tap)       cudaEventDestroy(ctx->ev_df_tap);
    if (ctx->d2h_stream)      cudaStreamDestroy(ctx->d2h_stream);

    free(ctx);
}

extern "C" gpu_prefill_ctx_t *gpu_prefill_ctx_create(const model_t *m, int chunk_cap, int max_seq) {
    if (!m || chunk_cap <= 0) return NULL;

    const int dim        = (int)m->embedding_length;
    const int n_expert   = (int)m->expert_count;
    const int k_used     = (int)m->expert_used_count;
    const int ffn_dim    = (int)m->expert_ffn_length;
    const int sh_ffn_dim = (int)m->expert_shared_ffn_len;
    const int n_layers   = (int)(m->block_count - m->nextn_predict_layers);

    const int head_dim   = m->key_length ? (int)m->key_length : (dim / (int)m->head_count);
    const int n_head     = (int)m->head_count;
    const int n_head_kv  = (int)m->head_count_kv;
    const int n_v_heads  = (int)m->ssm_n_v_heads;
    const int qkv_dim    = (int)m->ssm_qkv_dim;
    const int value_dim  = (int)m->ssm_value_dim;

    if (m->n_attn_layers > 0) {
        kv_cache_ensure((int)m->n_attn_layers, n_head_kv, max_seq, head_dim);
    }

    size_t max_exp_bytes = 0;
    for (int il = 0; il < n_layers; ++il) {
        const model_layer_t *L = &m->layers[il];
        const size_t gb = ggml_row_size((ggml_type_t)L->ffn_gate_exps.info.type, dim) * (size_t)ffn_dim;
        const size_t ub = ggml_row_size((ggml_type_t)L->ffn_up_exps.info.type,   dim) * (size_t)ffn_dim;
        const size_t db = ggml_row_size((ggml_type_t)L->ffn_down_exps.info.type, ffn_dim) * (size_t)dim;
        const size_t tot = gb + ub + db;
        if (tot > max_exp_bytes) max_exp_bytes = tot;
    }

    const int sub_cap = (chunk_cap < PREFILL_MIX_SUB) ? chunk_cap : PREFILL_MIX_SUB;

    gpu_prefill_ctx_t *ctx = (gpu_prefill_ctx_t*)calloc(1, sizeof(gpu_prefill_ctx_t));
    if (!ctx) return NULL;
    ctx->chunk_cap  = chunk_cap;
    ctx->sub_cap    = sub_cap;
    ctx->dim        = dim;
    ctx->n_expert   = n_expert;
    ctx->k_used     = k_used;
    ctx->ffn_dim    = ffn_dim;
    ctx->sh_ffn_dim = sh_ffn_dim;
    ctx->dflash_on  = dflash_active() ? 1 : 0;
    if (ctx->dflash_on) {
        int max_tk = -1;
        for (int il = 0; il < n_layers; ++il) {
            const int tk = dflash_tap_index((uint32_t)il);
            if (tk > max_tk) max_tk = tk;
        }
        ctx->df_n_taps = (max_tk >= 0) ? (max_tk + 1) : 0;
        if (ctx->df_n_taps > DFLASH_MAX_TAPS) ctx->df_n_taps = DFLASH_MAX_TAPS;
        if (ctx->df_n_taps > 0) {
            ctx->h_df_taps  = (float*)gpu_host_alloc((size_t)ctx->df_n_taps * chunk_cap * dim * sizeof(float));
            ctx->h_df_stage = (float*)gpu_host_alloc((size_t)56 * ctx->df_n_taps * dim * sizeof(float));
            if (!ctx->h_df_taps || !ctx->h_df_stage) {
                gpu_prefill_ctx_free(ctx);
                return NULL;
            }
        }
    }

    ctx->h_embd     = (float*)gpu_host_alloc((size_t)chunk_cap * dim * sizeof(float));
    ctx->h_router   = (float*)gpu_host_alloc((size_t)chunk_cap * n_expert * sizeof(float));
    ctx->h_topk_ids = (int*)malloc((size_t)chunk_cap * k_used * sizeof(int));
    ctx->h_topk_w   = (float*)malloc((size_t)chunk_cap * k_used * sizeof(float));

    ctx->d_gate_tbl = (const void**)malloc((size_t)n_expert * sizeof(void*));
    ctx->d_up_tbl   = (const void**)malloc((size_t)n_expert * sizeof(void*));
    ctx->d_down_tbl = (const void**)malloc((size_t)n_expert * sizeof(void*));
    ctx->h_gate_tbl = (const void**)malloc((size_t)n_expert * sizeof(void*));
    ctx->h_up_tbl   = (const void**)malloc((size_t)n_expert * sizeof(void*));
    ctx->h_down_tbl = (const void**)malloc((size_t)n_expert * sizeof(void*));
    ctx->used_exp   = (uint8_t*)malloc((size_t)n_expert * sizeof(uint8_t));
    ctx->hit_slots  = (int*)malloc((size_t)n_expert * sizeof(int));

    if (!ctx->h_embd || !ctx->h_router || !ctx->h_topk_ids || !ctx->h_topk_w ||
        !ctx->d_gate_tbl || !ctx->d_up_tbl || !ctx->d_down_tbl ||
        !ctx->h_gate_tbl || !ctx->h_up_tbl || !ctx->h_down_tbl ||
        !ctx->used_exp || !ctx->hit_slots) {
        gpu_prefill_ctx_free(ctx);
        return NULL;
    }

    int dim_a = qkv_dim;
    if (2 * n_head * head_dim > dim_a) dim_a = 2 * n_head * head_dim;
    if (sh_ffn_dim > dim_a) dim_a = sh_ffn_dim;

    int dim_b = value_dim;
    if (2 * n_head_kv * head_dim > dim_b) dim_b = 2 * n_head_kv * head_dim;
    if (sh_ffn_dim > dim_b) dim_b = sh_ffn_dim;

    int dim_c = value_dim;
    if (n_head * head_dim > dim_c) dim_c = n_head * head_dim;
    if (sh_ffn_dim > dim_c) dim_c = sh_ffn_dim;

    int dim_d = value_dim;
    if (n_head * head_dim > dim_d) dim_d = n_head * head_dim;

    const int nv = n_v_heads > 0 ? n_v_heads : 1;

    // Allocate fixed activation buffers BEFORE MoE banks so tuff_prefill_moe sees exact free VRAM.
    if (try_cuda_malloc((void**)&ctx->d_res,       (size_t)chunk_cap * dim * sizeof(float)) != 0 ||
        try_cuda_malloc((void**)&ctx->d_norm,      (size_t)chunk_cap * dim * sizeof(float)) != 0 ||
        try_cuda_malloc((void**)&ctx->d_buf_a,     (size_t)sub_cap   * dim_a * sizeof(float)) != 0 ||
        try_cuda_malloc((void**)&ctx->d_buf_b,     (size_t)sub_cap   * dim_b * sizeof(float)) != 0 ||
        try_cuda_malloc((void**)&ctx->d_buf_c,     (size_t)sub_cap   * dim_c * sizeof(float)) != 0 ||
        try_cuda_malloc((void**)&ctx->d_buf_d,     (size_t)sub_cap   * dim_d * sizeof(float)) != 0 ||
        try_cuda_malloc((void**)&ctx->d_beta,      (size_t)sub_cap   * nv * sizeof(float)) != 0 ||
        try_cuda_malloc((void**)&ctx->d_alpha,     (size_t)sub_cap   * nv * sizeof(float)) != 0 ||
        try_cuda_malloc((void**)&ctx->d_router,    (size_t)chunk_cap * n_expert * sizeof(float)) != 0 ||
        try_cuda_malloc((void**)&ctx->d_sh_ginp,   (size_t)sub_cap   * sizeof(float)) != 0 ||
        try_cuda_malloc((void**)&ctx->d_shexp_out, (size_t)sub_cap   * dim * sizeof(float)) != 0 ||
        try_cuda_malloc((void**)&ctx->d_moe_out,   (size_t)chunk_cap * dim * sizeof(float)) != 0) {
        gpu_prefill_ctx_free(ctx);
        return NULL;
    }

    ctx->moe_ctx = tuff_prefill_moe_ctx_create(chunk_cap, k_used, n_expert, ffn_dim, max_exp_bytes);
    if (!ctx->moe_ctx) {
        gpu_prefill_ctx_free(ctx);
        return NULL;
    }

    if (cudaStreamCreateWithFlags(&ctx->d2h_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->ev_router_ready, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->ev_router_d2h, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ctx->ev_df_tap, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        gpu_prefill_ctx_free(ctx);
        return NULL;
    }

    return ctx;
}

extern "C" int gpu_prefill_chunk_run(
        gpu_prefill_ctx_t *ctx,
        const model_t *m,
        const int32_t *tokens,
        int c,
        int pos0,
        int max_seq,
        uint64_t tok_base) {
    if (!ctx || !m || !tokens || c <= 0 || c > ctx->chunk_cap) return -1;

    const cudaStream_t stream = 0;
    const int dim        = ctx->dim;
    const int n_expert   = ctx->n_expert;
    const int k_used     = ctx->k_used;
    const int ffn_dim    = ctx->ffn_dim;
    const int sh_ffn_dim = ctx->sh_ffn_dim;
    const float eps      = m->rms_norm_eps;
    const int n_layers   = (int)(m->block_count - m->nextn_predict_layers);

    // 1. Dequantize `c` token embeddings into pinned staging and H2D upload once
    const uint8_t *embd_base = (const uint8_t*)m->token_embd.data;
    const size_t embd_row_bytes = ggml_row_size((ggml_type_t)m->token_embd.info.type, dim);
    for (int t = 0; t < c; ++t) {
        dequantize_row((ggml_type_t)m->token_embd.info.type,
                       embd_base + (size_t)tokens[t] * embd_row_bytes,
                       ctx->h_embd + (size_t)t * dim,
                       dim);
    }
    CUDA_CHECK(cudaMemcpyAsync(ctx->d_res, ctx->h_embd, (size_t)c * dim * sizeof(float),
                               cudaMemcpyHostToDevice, stream));

    int attn_layer_idx  = 0;
    int delta_layer_idx = 0;
    moe_policy_t *pol = gpu_get_moe_policy();

    const tuff_router_cfg_t router_cfg = {
        .n_experts    = n_expert,
        .top_k        = k_used,
        .mode         = TUFF_ROUTER_SOFTMAX_TOPK_RENORM,
        .weight_scale = 1.0f,
        .renorm       = 1,
    };

    const char *prof_env = getenv("TUFF_PREFILL_PROF");
    const int prof_on = (prof_env && prof_env[0] == '1');
    double pt_delta = 0.0, pt_gqa = 0.0, pt_sh = 0.0, pt_router = 0.0, pt_moe = 0.0;

    for (int il = 0; il < n_layers; ++il) {
        const model_layer_t *L = &m->layers[il];

        int df_layer_tapped = 0;
        if (ctx->dflash_on && ctx->h_df_taps) {
            const int tk = dflash_tap_index((uint32_t)il);
            if (tk >= 0 && tk < ctx->df_n_taps) {
                CUDA_CHECK(cudaEventRecord(ctx->ev_router_ready, stream));
                CUDA_CHECK(cudaStreamWaitEvent(ctx->d2h_stream, ctx->ev_router_ready, 0));
                CUDA_CHECK(cudaMemcpyAsync(
                    ctx->h_df_taps + (size_t)tk * ctx->chunk_cap * dim,
                    ctx->d_res,
                    (size_t)c * dim * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    ctx->d2h_stream));
                CUDA_CHECK(cudaEventRecord(ctx->ev_df_tap, ctx->d2h_stream));
                df_layer_tapped = 1;
            }
        }

        // 2a. Pre-attention RMSNorm (full chunk)
        prefill_rms_norm_kernel<<<c, 256, 0, stream>>>(
            ctx->d_norm, ctx->d_res, (const float*)L->attn_norm.dev, dim, eps);
        CUDA_CHECK_LAST();

        // 2b. Token Mixer (micro-sliced by ctx->sub_cap so intermediate buffers stay small at S=1024..2048)
        double t_mix0 = 0.0;
        if (prof_on) { CUDA_CHECK(cudaStreamSynchronize(stream)); t_mix0 = prefill_prof_now(); }
        if (L->type == LAYER_TYPE_DELTA_NET) {
            const int key_dim     = (int)m->ssm_key_dim;
            const int value_dim   = (int)m->ssm_value_dim;
            const int qkv_dim     = (int)m->ssm_qkv_dim;
            const int n_k_heads   = (int)m->ssm_n_k_heads;
            const int n_v_heads   = (int)m->ssm_n_v_heads;
            const int head_k_dim  = (int)m->ssm_head_k_dim;
            const int head_v_dim  = (int)m->ssm_head_v_dim;
            const int conv_kernel = (int)m->ssm_conv_kernel;
            const float scale_q   = 1.0f / sqrtf((float)head_k_dim);

            float *d_qkv      = ctx->d_buf_a;
            float *d_z        = ctx->d_buf_b;
            float *d_gated    = ctx->d_buf_c;
            float *d_dnet_out = ctx->d_buf_d;
            float *conv_state = g_dconv_all + (size_t)delta_layer_idx * conv_kernel * qkv_dim;
            float *S_layer    = g_dstate_all + (size_t)delta_layer_idx * n_v_heads * head_v_dim * head_k_dim;

            for (int s0 = 0; s0 < c; s0 += ctx->sub_cap) {
                const int sc = (c - s0 < ctx->sub_cap) ? (c - s0) : ctx->sub_cap;
                const float *d_norm_s = ctx->d_norm + (size_t)s0 * dim;
                float *d_res_s        = ctx->d_res  + (size_t)s0 * dim;

                tuff_prefill_gemm_dense((int)L->attn_qkv.info.type, L->attn_qkv.dev,
                                        d_norm_s, d_qkv, sc, dim, qkv_dim, 0, stream);
                tuff_prefill_gemm_dense((int)L->attn_gate.info.type, L->attn_gate.dev,
                                        d_norm_s, d_z, sc, dim, value_dim, 0, stream);
                tuff_prefill_gemm_dense((int)L->ssm_beta.info.type, L->ssm_beta.dev,
                                        d_norm_s, ctx->d_beta, sc, dim, n_v_heads, 0, stream);
                tuff_prefill_gemm_dense((int)L->ssm_alpha.info.type, L->ssm_alpha.dev,
                                        d_norm_s, ctx->d_alpha, sc, dim, n_v_heads, 0, stream);

                prefill_delta_conv_kernel<<<(qkv_dim + 255) / 256, 256, 0, stream>>>(
                    conv_state, d_qkv, (const float*)L->ssm_conv1d.dev, sc, qkv_dim, conv_kernel);
                CUDA_CHECK_LAST();

                prefill_delta_recurrence_kernel<<<n_v_heads * 4, 128, 0, stream>>>(
                    S_layer, d_qkv, ctx->d_beta, ctx->d_alpha,
                    (const float*)L->ssm_dt_bias.dev, (const float*)L->ssm_a.dev,
                    d_dnet_out, scale_q, eps, sc, n_k_heads, n_v_heads,
                    head_k_dim, head_v_dim, key_dim, qkv_dim);
                CUDA_CHECK_LAST();

                prefill_delta_norm_gate_kernel<<<sc * n_v_heads, head_v_dim, 0, stream>>>(
                    d_gated, d_dnet_out, d_z, (const float*)L->ssm_norm.dev, n_v_heads, head_v_dim, eps);
                CUDA_CHECK_LAST();

                if (s0 == 0 && df_layer_tapped) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ctx->ev_df_tap, 0));
                }
                tuff_prefill_gemm_dense((int)L->ssm_out.info.type, L->ssm_out.dev,
                                        d_gated, d_res_s, sc, value_dim, dim, 1, stream);
            }

            delta_layer_idx++;
        } else {
            const int head_dim   = m->key_length ? (int)m->key_length : (dim / (int)m->head_count);
            const int n_head     = (int)m->head_count;
            const int n_head_kv  = (int)m->head_count_kv;
            const int q_full_dim = (int)L->attn_q.info.dims[1];
            const int k_dim      = (int)L->attn_k.info.dims[1];
            const int v_dim      = (int)L->attn_v.info.dims[1];
            const float scale    = 1.0f / sqrtf((float)head_dim);

            for (int s0 = 0; s0 < c; s0 += ctx->sub_cap) {
                const int sc = (c - s0 < ctx->sub_cap) ? (c - s0) : ctx->sub_cap;
                const float *d_norm_s = ctx->d_norm + (size_t)s0 * dim;
                float *d_res_s        = ctx->d_res  + (size_t)s0 * dim;

                float *d_q_full     = ctx->d_buf_a;
                float *d_k          = ctx->d_buf_b;
                float *d_v          = ctx->d_buf_b + (size_t)sc * k_dim;
                float *d_q          = ctx->d_buf_c;
                float *d_gate       = ctx->d_buf_d;
                float *d_concat_out = ctx->d_buf_a; // aliases d_q_full after qk_split_norm_rope

                tuff_prefill_gemm_dense((int)L->attn_q.info.type, L->attn_q.dev,
                                        d_norm_s, d_q_full, sc, dim, q_full_dim, 0, stream);
                tuff_prefill_gemm_dense((int)L->attn_k.info.type, L->attn_k.dev,
                                        d_norm_s, d_k, sc, dim, k_dim, 0, stream);
                tuff_prefill_gemm_dense((int)L->attn_v.info.type, L->attn_v.dev,
                                        d_norm_s, d_v, sc, dim, v_dim, 0, stream);

                prefill_qk_split_norm_rope_kernel<<<sc * (n_head + n_head_kv), head_dim, 0, stream>>>(
                    d_q, d_gate, d_q_full, (const float*)L->attn_q_norm.dev, n_head,
                    d_k, d_k, (const float*)L->attn_k_norm.dev, n_head_kv,
                    head_dim, eps, (int)m->rope_dim_count, pos0 + s0,
                    m->rope_dim_sections[0], m->rope_dim_sections[1],
                    m->rope_dim_sections[2], m->rope_dim_sections[3], m->rope_freq_base);
                CUDA_CHECK_LAST();

                const int gqa_ratio = n_head / n_head_kv;
                const unsigned gz = (unsigned)((gqa_ratio + 1) / 2);

                if (g_kv_quant_mode == KV_QUANT_Q8_0) {
                    prefill_kv_write_kernel<KV_QUANT_Q8_0><<<sc * n_head_kv, head_dim, 0, stream>>>(
                        g_dk_cache, g_dv_cache, d_k, d_v, n_head_kv, max_seq, head_dim, attn_layer_idx, pos0 + s0);
                    CUDA_CHECK_LAST();

                    dim3 grid((unsigned)((sc + 1) / 2), (unsigned)n_head_kv, gz);
                    if (head_dim == 128) {
                        prefill_gqa_attn_kernel<128, KV_QUANT_Q8_0><<<grid, 128, 0, stream>>>(
                            g_dk_cache, g_dv_cache, d_q, d_gate, d_concat_out,
                            sc, n_head, n_head_kv, max_seq, attn_layer_idx, pos0 + s0, scale);
                    } else {
                        prefill_gqa_attn_kernel<256, KV_QUANT_Q8_0><<<grid, 256, 0, stream>>>(
                            g_dk_cache, g_dv_cache, d_q, d_gate, d_concat_out,
                            sc, n_head, n_head_kv, max_seq, attn_layer_idx, pos0 + s0, scale);
                    }
                } else {
                    prefill_kv_write_kernel<KV_QUANT_F32><<<sc * n_head_kv, head_dim, 0, stream>>>(
                        g_dk_cache, g_dv_cache, d_k, d_v, n_head_kv, max_seq, head_dim, attn_layer_idx, pos0 + s0);
                    CUDA_CHECK_LAST();

                    dim3 grid((unsigned)((sc + 1) / 2), (unsigned)n_head_kv, gz);
                    if (head_dim == 128) {
                        prefill_gqa_attn_kernel<128, KV_QUANT_F32><<<grid, 128, 0, stream>>>(
                            g_dk_cache, g_dv_cache, d_q, d_gate, d_concat_out,
                            sc, n_head, n_head_kv, max_seq, attn_layer_idx, pos0 + s0, scale);
                    } else {
                        prefill_gqa_attn_kernel<256, KV_QUANT_F32><<<grid, 256, 0, stream>>>(
                            g_dk_cache, g_dv_cache, d_q, d_gate, d_concat_out,
                            sc, n_head, n_head_kv, max_seq, attn_layer_idx, pos0 + s0, scale);
                    }
                }
                CUDA_CHECK_LAST();

                if (s0 == 0 && df_layer_tapped) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ctx->ev_df_tap, 0));
                }
                tuff_prefill_gemm_dense((int)L->attn_output.info.type, L->attn_output.dev,
                                        d_concat_out, d_res_s, sc, n_head * head_dim, dim, 1, stream);
            }

            attn_layer_idx++;
        }
        if (prof_on) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const double dt = prefill_prof_now() - t_mix0;
            if (L->type == LAYER_TYPE_DELTA_NET) pt_delta += dt;
            else pt_gqa += dt;
        }

        // 2c. Post-attention RMSNorm -> d_norm[c, dim]
        prefill_rms_norm_kernel<<<c, 256, 0, stream>>>(
            ctx->d_norm, ctx->d_res, (const float*)L->post_attention_norm.dev, dim, eps);
        CUDA_CHECK_LAST();

        // 2d. Router GEMM + async D2H overlapped with Shared Expert on GPU
        tuff_prefill_gemm_dense((int)L->ffn_gate_inp.info.type, L->ffn_gate_inp.dev,
                                ctx->d_norm, ctx->d_router, c, dim, n_expert, 0, stream);
        CUDA_CHECK(cudaEventRecord(ctx->ev_router_ready, stream));
        CUDA_CHECK(cudaStreamWaitEvent(ctx->d2h_stream, ctx->ev_router_ready, 0));
        CUDA_CHECK(cudaMemcpyAsync(ctx->h_router, ctx->d_router, (size_t)c * n_expert * sizeof(float),
                                   cudaMemcpyDeviceToHost, ctx->d2h_stream));
        CUDA_CHECK(cudaEventRecord(ctx->ev_router_d2h, ctx->d2h_stream));

        // 2e. Shared Expert on GPU (micro-sliced by sub_cap, accumulates directly into d_res)
        double t_sh0 = 0.0;
        if (prof_on) { CUDA_CHECK(cudaStreamSynchronize(stream)); t_sh0 = prefill_prof_now(); }
        for (int s0 = 0; s0 < c; s0 += ctx->sub_cap) {
            const int sc = (c - s0 < ctx->sub_cap) ? (c - s0) : ctx->sub_cap;
            const float *d_norm_s = ctx->d_norm + (size_t)s0 * dim;
            float *d_sh_gate      = ctx->d_buf_a;
            float *d_sh_up        = ctx->d_buf_b;
            float *d_sh_act       = ctx->d_buf_c;

            tuff_prefill_gemm_dense((int)L->ffn_gate_shexp.info.type, L->ffn_gate_shexp.dev,
                                    d_norm_s, d_sh_gate, sc, dim, sh_ffn_dim, 0, stream);
            tuff_prefill_gemm_dense((int)L->ffn_up_shexp.info.type, L->ffn_up_shexp.dev,
                                    d_norm_s, d_sh_up, sc, dim, sh_ffn_dim, 0, stream);
            prefill_swiglu_kernel<<<(sc * sh_ffn_dim + 255) / 256, 256, 0, stream>>>(
                d_sh_act, d_sh_gate, d_sh_up, sc * sh_ffn_dim);
            CUDA_CHECK_LAST();
            tuff_prefill_gemm_dense((int)L->ffn_down_shexp.info.type, L->ffn_down_shexp.dev,
                                    d_sh_act, ctx->d_shexp_out, sc, sh_ffn_dim, dim, 0, stream);
            if (L->ffn_gate_inp_shexp.dev) {
                tuff_prefill_gemm_dense((int)L->ffn_gate_inp_shexp.info.type, L->ffn_gate_inp_shexp.dev,
                                        d_norm_s, ctx->d_sh_ginp, sc, dim, 1, 0, stream);
                dim3 sgrid((unsigned)((dim + 255) / 256), (unsigned)sc, 1u);
                prefill_scale_shexp_kernel<<<sgrid, 256, 0, stream>>>(
                    ctx->d_shexp_out, ctx->d_sh_ginp, sc, dim);
                CUDA_CHECK_LAST();
            }
            prefill_add1_kernel<<<(sc * dim + 255) / 256, 256, 0, stream>>>(
                ctx->d_res + (size_t)s0 * dim, ctx->d_shexp_out, sc * dim);
            CUDA_CHECK_LAST();
        }
        if (prof_on) { CUDA_CHECK(cudaStreamSynchronize(stream)); pt_sh += prefill_prof_now() - t_sh0; }

        // 2f. Wait for router D2H, run host Top-K + policy observe, build MoE descriptor
        double t_r0 = 0.0;
        if (prof_on) t_r0 = prefill_prof_now();
        CUDA_CHECK(cudaEventSynchronize(ctx->ev_router_d2h));
        memset(ctx->used_exp, 0, (size_t)n_expert * sizeof(uint8_t));

        for (int t = 0; t < c; ++t) {
            int   *ids_t = ctx->h_topk_ids + (size_t)t * k_used;
            float *w_t   = ctx->h_topk_w   + (size_t)t * k_used;
            tuff_moe_router_topk(&router_cfg, ctx->h_router + (size_t)t * n_expert, NULL, ids_t, w_t);
            for (int k = 0; k < k_used; ++k) {
                const int e = ids_t[k];
                if (e >= 0 && e < n_expert) ctx->used_exp[e] = 1;
            }
            if (pol) {
                moe_policy_set_step(pol, (int)(tok_base + (uint64_t)t));
                moe_policy_observe(pol, il, ids_t, k_used);
            }
        }

        const ggml_type_t gtype = (ggml_type_t)L->ffn_gate_exps.info.type;
        const ggml_type_t utype = (ggml_type_t)L->ffn_up_exps.info.type;
        const ggml_type_t dtype = (ggml_type_t)L->ffn_down_exps.info.type;
        const size_t gate_bytes = ggml_row_size(gtype, dim) * (size_t)ffn_dim;
        const size_t up_bytes   = ggml_row_size(utype, dim) * (size_t)ffn_dim;
        const size_t down_bytes = ggml_row_size(dtype, ffn_dim) * (size_t)dim;

        int n_hits = 0;
        for (int e = 0; e < n_expert; ++e) {
            ctx->h_gate_tbl[e] = (const uint8_t*)L->ffn_gate_exps.data + (size_t)e * gate_bytes;
            ctx->h_up_tbl[e]   = (const uint8_t*)L->ffn_up_exps.data   + (size_t)e * up_bytes;
            ctx->h_down_tbl[e] = (const uint8_t*)L->ffn_down_exps.data + (size_t)e * down_bytes;

            if (ctx->used_exp[e] && gpu_expert_is_resident((uint32_t)il, e)) {
                const int slot = gpu_expert_lookup((uint32_t)il, e);
                if (slot >= 0) {
                    ctx->d_gate_tbl[e] = gpu_expert_dev_ptr(slot, 0);
                    ctx->d_up_tbl[e]   = gpu_expert_dev_ptr(slot, 1);
                    ctx->d_down_tbl[e] = gpu_expert_dev_ptr(slot, 2);
                    ctx->hit_slots[n_hits++] = slot;
                    continue;
                }
            }
            ctx->d_gate_tbl[e] = NULL;
            ctx->d_up_tbl[e]   = NULL;
            ctx->d_down_tbl[e] = NULL;
        }
        if (n_hits > 0) {
            gpu_expert_cache_wait_slots(ctx->hit_slots, n_hits);
        }

        tuff_prefill_moe_layer_desc_t desc;
        memset(&desc, 0, sizeof(desc));
        desc.n_experts       = n_expert;
        desc.k_used          = k_used;
        desc.in_dim          = dim;
        desc.ffn_dim         = ffn_dim;
        desc.gu_type         = (int)gtype;
        desc.down_type       = (int)dtype;
        desc.fused_gu        = 0;
        desc.gate_bytes      = gate_bytes;
        desc.up_bytes        = up_bytes;
        desc.down_bytes      = down_bytes;
        desc.act_mode        = TUFF_MOE_ACT_SWIGLU;
        desc.act_beta        = 0.0f;
        desc.act_linear_beta = 0.0f;
        desc.d_gate          = ctx->d_gate_tbl;
        desc.d_up            = ctx->d_up_tbl;
        desc.d_down          = ctx->d_down_tbl;
        desc.h_gate          = ctx->h_gate_tbl;
        desc.h_up            = ctx->h_up_tbl;
        desc.h_down          = ctx->h_down_tbl;
        desc.h_scale_gu      = NULL;
        desc.h_scale_down    = NULL;

        if (prof_on) pt_router += prefill_prof_now() - t_r0;
        double t_m0 = 0.0;
        if (prof_on) t_m0 = prefill_prof_now();
        if (tuff_prefill_moe_layer(ctx->moe_ctx, &desc, c,
                                   ctx->h_topk_ids, ctx->h_topk_w,
                                   ctx->d_norm, ctx->d_moe_out, stream) != 0) {
            return -1;
        }

        // 2g. Residual add: d_res += d_moe_out (d_shexp_out was already added per micro-slice)
        const int total_res = c * dim;
        prefill_add1_kernel<<<(total_res + 255) / 256, 256, 0, stream>>>(
            ctx->d_res, ctx->d_moe_out, total_res);
        CUDA_CHECK_LAST();
        if (prof_on) { CUDA_CHECK(cudaStreamSynchronize(stream)); pt_moe += prefill_prof_now() - t_m0; }
    }
    if (prof_on) {
        fprintf(stderr, "[PREFILL-PROF] c=%d delta=%.3fs gqa=%.3fs shexp=%.3fs router=%.3fs moe=%.3fs sum=%.3fs\n",
                c, pt_delta, pt_gqa, pt_sh, pt_router, pt_moe, pt_delta + pt_gqa + pt_sh + pt_router + pt_moe);
    }

    if (ctx->dflash_on && ctx->h_df_taps && ctx->df_n_taps > 0) {
        CUDA_CHECK(cudaStreamSynchronize(ctx->d2h_stream));
        const int n_taps = ctx->df_n_taps;
        for (int t0 = 0; t0 < c; ) {
            const int pend = dflash_pending();
            int avail = (DFLASH_PEND_MAX - 4) - pend;
            if (avail <= 0) avail = DFLASH_PEND_MAX - pend;
            if (avail <= 0) {
                dflash_commit(0, 0);
                continue;
            }
            int b = c - t0;
            if (b > avail) b = avail;
            if (b > 56) b = 56;
            for (int j = 0; j < b; ++j) {
                for (int tk = 0; tk < n_taps; ++tk) {
                    memcpy(ctx->h_df_stage + ((size_t)j * n_taps + tk) * dim,
                           ctx->h_df_taps + ((size_t)tk * ctx->chunk_cap + (t0 + j)) * dim,
                           (size_t)dim * sizeof(float));
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(dflash_tap_dst(pend, 0), ctx->h_df_stage,
                                       (size_t)b * n_taps * dim * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
            dflash_commit(b, pos0 + t0);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            t0 += b;
        }
    }

    return 0;
}

extern "C" void gpu_prefill_copy_last_to_res_x(const gpu_prefill_ctx_t *ctx, int c, int dim) {
    if (!ctx || c <= 0 || !g_d_res_x) return;
    const float *last_row = ctx->d_res + (size_t)(c - 1) * dim;
    CUDA_CHECK(cudaMemcpyAsync(g_d_res_x, last_row, (size_t)dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, 0));
}
