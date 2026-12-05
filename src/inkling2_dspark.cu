// DSpark speculative drafter for Inkling 2 Mini (inkling2_loop).
// Reference: llama.cpp src/models/dspark.cpp, src/models/dflash.cpp, and common/speculative.cpp.

extern "C" {
#include "gguf_parser.h"
}
#include "inkling2_dspark.h"
#include "inkling2_gpu.h"
#include "cuda_check.h"

#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DSPARK_MAX_LAYERS  8
#define DSPARK_MAX_TAPS    8
#define DSPARK_PEND_MAX    64
#define DSPARK_STAGE_MAX   8
#define DSPARK_BLOCK_MAX   8
#define DSPARK_FRNN_RING   64

#define DSPARK_QK8_1       32
#define DSPARK_QI8_0       8
#define DSPARK_VDR_Q8_0    2

typedef struct {
    __half2 ds;
    int8_t  qs[DSPARK_QK8_1];
} dspark_block_q8_1;
GGML_STATIC_ASSERT(sizeof(dspark_block_q8_1) == 36, "wrong q8_1 block size/padding");

typedef struct {
    int          is_swa;
    const float *ctx_mix;        // [n_taps] F32
    const float *ctx_norm;       // [dim] F32
    const void  *attn_k_ctx;     // [dim, kv_dim] Q8_0
    const float *attn_k_ctx_norm;// [hd] F32
    const void  *attn_v_ctx;     // [dim, kv_dim] Q8_0

    const float *attn_norm;      // [dim] F32
    const void  *attn_q;         // [dim, q_dim] Q8_0
    const void  *attn_k;         // [dim, kv_dim] Q8_0
    const void  *attn_v;         // [dim, kv_dim] Q8_0
    const float *attn_q_norm;    // [hd] F32
    const float *attn_k_norm;    // [hd] F32
    const void  *attn_output;    // [q_dim, dim] Q8_0

    const float *ffn_norm;       // [dim] F32
    const void  *ffn_gate;       // [dim, ffn_dim] Q8_0
    const void  *ffn_up;         // [dim, ffn_dim] Q8_0
    const void  *ffn_down;       // [ffn_dim, dim] Q8_0
} dspark_layer_t;

typedef struct {
    int32_t tok;
    float   conf;
} dspark_step_res_t;

static struct {
    int active;
    gguf_context_t *gguf;
    const inkling2_model_t *target;
    cudaStream_t stream;
    cudaStream_t last_tap_stream;
    cudaEvent_t  ev_sync;

    // Geometry & hyperparameters
    int n_layer;
    int dim;
    int ffn_dim;
    int n_head;
    int n_kv;
    int hd;
    int n_rot;
    int swa_window;
    int max_ctx;
    int block_size;
    int n_taps;
    int rank;
    int vocab_draft;
    int sample_from_anchor;
    int has_markov_context;
    float eps;
    float theta;
    float softcap;
    int target_layers[DSPARK_MAX_TAPS];

    // Device weights
    const float *tok_embd_norm;   // [dim] F32
    const float *mask_embd;       // [dim, block_size - 1] F32
    const float *out_norm;        // [dim] F32
    const float *markov_ctx_mix;  // [n_taps] F32
    const float *markov_ctx_norm; // [dim] F32
    const void  *markov_w2_w;     // [rank, vocab_draft] BF16
    const float *markov_w2_b;     // [vocab_draft] F32
    const void  *joint_proj_w;    // [2*rank + 2*dim, 3*rank] BF16
    const float *joint_proj_b;    // [3*rank] F32
    dspark_layer_t L[DSPARK_MAX_LAYERS];
    const float **d_ctx_mix_ptrs; // device array [n_layer + 1]
    const float **d_ctx_norm_ptrs;// device array [n_layer + 1]

    // Host mmap pointer for markov_w1.weight [rank, vocab_draft] BF16
    const uint16_t *markov_w1_host;

    // Tracked GPU allocations for clean teardown
    void **gpu_allocs;
    int    n_gpu_allocs;
    int    cap_gpu_allocs;

    // Context KV cache per layer
    __half *kc[DSPARK_MAX_LAYERS];
    __half *vc[DSPARK_MAX_LAYERS];
    int     kv_cap[DSPARK_MAX_LAYERS];
    int    *ring_pos_swa;
    int    *ring_pos_full;
    int     ctx_hi;

    // Tap staging & pending injection buffers
    float *d_single_taps;         // [n_taps, dim]
    float *d_stage_taps;          // [DSPARK_STAGE_MAX, n_taps, dim]
    float *d_pend;                // [DSPARK_PEND_MAX, n_taps, dim]
    int    pend_pos[DSPARK_PEND_MAX];
    int    n_pend;

    // f_rnn ring buffer for last committed tokens
    float *d_frnn_ring;           // [DSPARK_FRNN_RING, dim]
    int    frnn_pos[DSPARK_FRNN_RING];

    // Block forward & injection scratch
    float *d_ctx_cur;             // [n_layer, 8, dim]
    float *d_x;                   // [DSPARK_BLOCK_MAX, dim]
    float *d_xn;                  // [DSPARK_BLOCK_MAX, dim]
    float *d_t1;                  // [DSPARK_BLOCK_MAX, dim]
    float *d_q;                   // [DSPARK_BLOCK_MAX, n_head * hd]
    float *d_kblk;                // [DSPARK_PEND_MAX or BLOCK_MAX, n_kv * hd]
    float *d_vblk;                // [DSPARK_PEND_MAX or BLOCK_MAX, n_kv * hd]
    float *d_att;                 // [DSPARK_BLOCK_MAX, n_head * hd]
    float *d_ffg;                 // [DSPARK_BLOCK_MAX, ffn_dim]
    float *d_ffu;                 // [DSPARK_BLOCK_MAX, ffn_dim]
    float *d_hidden;              // [DSPARK_BLOCK_MAX, dim]
    dspark_block_q8_1 *d_xq8;     // max(8*ffn_dim, 8*q_dim, 8*dim) / 32
    float *d_base_logits;         // [(DSPARK_BLOCK_MAX - 1), vocab_draft]

    // Markov RNN scratch
    float *d_state;               // [rank]
    float *d_w1_prev;             // [rank]
    float *d_joint;               // [3 * rank]
    float *d_markov;              // [rank]
    float *d_block_max;           // [vocab_draft / 8 + 1]
    int   *d_block_idx;           // [vocab_draft / 8 + 1]
    float *d_block_lse;           // [vocab_draft / 8 + 1]
    dspark_step_res_t *d_step_res;// [1]

    // Position & slot buffers
    int *d_inj_pos;               // [8]
    int *d_frnn_slots;            // [8]
    int *d_block_pos;             // [DSPARK_BLOCK_MAX]
    int *d_n_ctx_swa;             // [1]
    int *d_n_ctx_full;            // [1]
    int *d_slots_swa;             // [swa_window]
    int *d_slots_full;            // [max_ctx]

    // Pinned host buffers
    float   *h_emb;               // [dim]
    float   *h_w1_prev;           // [rank]
    dspark_step_res_t *h_step_res;// [1]
    int     *h_inj_pos;           // [8]
    int     *h_frnn_slots;        // [8]
    int     *h_block_pos;         // [DSPARK_BLOCK_MAX + 2] (block_pos[0..7], n_swa, n_full)
    int     *h_slots_swa;         // [swa_window]
    int     *h_slots_full;        // [max_ctx]

    // CUDA graphs for block forward + LM head per k in 1..DSPARK_BLOCK_MAX-1
    int              use_graphs;
    cudaGraphExec_t  graph_exec[DSPARK_BLOCK_MAX];
} g_ds;

// -----------------------------------------------------------------------------
// Allocation helpers
// -----------------------------------------------------------------------------
static void *ds_malloc_gpu(size_t bytes) {
    void *p = NULL;
    CUDA_CHECK(cudaMalloc(&p, bytes > 0 ? bytes : 16));
    if (g_ds.n_gpu_allocs == g_ds.cap_gpu_allocs) {
        int new_cap = g_ds.cap_gpu_allocs ? g_ds.cap_gpu_allocs * 2 : 128;
        void **arr = (void **)realloc(g_ds.gpu_allocs, (size_t)new_cap * sizeof(void *));
        if (!arr) {
            fprintf(stderr, "[DSPARK] host OOM tracking GPU allocations\n");
            abort();
        }
        g_ds.gpu_allocs = arr;
        g_ds.cap_gpu_allocs = new_cap;
    }
    g_ds.gpu_allocs[g_ds.n_gpu_allocs++] = p;
    return p;
}

static const gguf_tensor_info_t *ds_req_tensor(const char *name) {
    const gguf_tensor_info_t *t = tuff_gguf_get_tensor(g_ds.gguf, name);
    if (!t) {
        fprintf(stderr, "[DSPARK] ERROR: missing tensor '%s'\n", name);
    }
    return t;
}

static const void *ds_upload_tensor(const char *name, ggml_type_t expected_type, size_t *bytes_acc) {
    const gguf_tensor_info_t *t = ds_req_tensor(name);
    if (!t) return NULL;
    if ((ggml_type_t)t->type != expected_type) {
        fprintf(stderr, "[DSPARK] ERROR: tensor '%s' type=%u expected=%u\n",
                name, t->type, (unsigned)expected_type);
        return NULL;
    }
    void *d = ds_malloc_gpu(t->size_bytes);
    CUDA_CHECK(cudaMemcpy(d, g_ds.gguf->tensor_data_blob + t->offset, t->size_bytes, cudaMemcpyHostToDevice));
    if (bytes_acc) *bytes_acc += t->size_bytes;
    return d;
}

static int ds_get_bool(const char *key, int default_val) {
    const gguf_kv_t *kv = tuff_gguf_get_kv(g_ds.gguf, key);
    if (!kv) return default_val;
    if (kv->type == GGUF_TYPE_BOOL) return kv->val.b ? 1 : 0;
    if (kv->type == GGUF_TYPE_UINT8) return kv->val.u8 ? 1 : 0;
    if (kv->type == GGUF_TYPE_INT8) return kv->val.i8 ? 1 : 0;
    return default_val;
}

static float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static float fp16_to_f32_host(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            u = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void dequant_row_host(ggml_type_t type, const uint8_t *base, int32_t row, int n, float *out) {
    if (type == GGML_TYPE_Q8_0) {
        const block_q8_0 *b = (const block_q8_0 *)base + (size_t)row * (n / QK8_0);
        for (int i = 0; i < n / QK8_0; ++i) {
            const float d = fp16_to_f32_host(b[i].d);
            for (int j = 0; j < QK8_0; ++j) {
                out[i * QK8_0 + j] = d * (float)b[i].qs[j];
            }
        }
    } else if (type == GGML_TYPE_F32) {
        memcpy(out, (const float *)base + (size_t)row * n, (size_t)n * sizeof(float));
    } else if (type == GGML_TYPE_BF16) {
        const uint16_t *p = (const uint16_t *)base + (size_t)row * n;
        for (int i = 0; i < n; ++i) out[i] = bf16_to_f32_host(p[i]);
    } else if (type == GGML_TYPE_F16) {
        const uint16_t *p = (const uint16_t *)base + (size_t)row * n;
        for (int i = 0; i < n; ++i) out[i] = fp16_to_f32_host(p[i]);
    } else {
        memset(out, 0, (size_t)n * sizeof(float));
    }
}

// -----------------------------------------------------------------------------
// Device helpers & kernels
// -----------------------------------------------------------------------------
static __device__ __forceinline__ float ds_warp_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, mask, 32);
    }
    return x;
}

static __device__ __forceinline__ float ds_h2f(uint16_t bits) {
    __half h;
    *(uint16_t *)&h = bits;
    return __half2float(h);
}

static __device__ __forceinline__ float ds_bf16_f32(uint16_t bits) {
    return __uint_as_float((uint32_t)bits << 16);
}

static __device__ __forceinline__ int ds_get_int_b2(const void *x, int i32) {
    const uint16_t *x16 = (const uint16_t *)x;
    return (int)((uint32_t)x16[2 * i32 + 0] | ((uint32_t)x16[2 * i32 + 1] << 16));
}

static __device__ __forceinline__ int ds_get_int_b4(const void *x, int i32) {
    return ((const int *)x)[i32];
}

static __device__ __forceinline__ float ds_vec_dot_q8_0_q8_1(
        const block_q8_0 * __restrict__ bq8_0,
        const dspark_block_q8_1 * __restrict__ bq8_1,
        int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < DSPARK_VDR_Q8_0; ++i) {
        const int v = ds_get_int_b2(bq8_0->qs, iqs + i);
        const int u = ds_get_int_b4(bq8_1->qs, iqs + i);
        sumi = __dp4a(v, u, sumi);
    }
    return ds_h2f(bq8_0->d) * __low2float(bq8_1->ds) * (float)sumi;
}

__global__ void dspark_embed_q8_0_kernel(
        const block_q8_0 * __restrict__ tok_embd,
        int token,
        float * __restrict__ out,
        int n_embd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const int nblk = n_embd / QK8_0;
    const block_q8_0 *b = tok_embd + (size_t)token * nblk + (i / QK8_0);
    out[i] = ds_h2f(b->d) * (float)b->qs[i % QK8_0];
}

// RMSNorm of T rows of length n (grid: T, block: 256). Safe for in-place.
__global__ void dspark_rmsnorm_kernel(
        const float * __restrict__ x,
        const float * __restrict__ w,
        float * __restrict__ y,
        int n,
        float eps) {
    const float *xr = x + (size_t)blockIdx.x * n;
    float *yr = y + (size_t)blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        s += v * v;
    }
    __shared__ float sh[8];
    s = ds_warp_sum(s);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tt = 0.0f;
        for (int k = 0; k < (blockDim.x >> 5); ++k) tt += sh[k];
        sh[0] = rsqrtf(tt / (float)n + eps);
    }
    __syncthreads();
    const float r = sh[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = xr[i] * r * w[i];
    }
}

// Per-head RMSNorm + NEOX RoPE. x: [T][nh][hd]; positions from pos[t].
__global__ void dspark_headnorm_rope_neox_kernel(
        float * __restrict__ x,
        const float * __restrict__ w,
        const int * __restrict__ pos,
        int nh,
        int hd,
        float eps,
        float theta,
        int apply_rope) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int i = threadIdx.x; // hd threads (128)
    float *v = x + ((size_t)t * nh + h) * hd;

    __shared__ float sv[256];
    __shared__ float sw[8];
    __shared__ float sr;

    float a = v[i];
    float s = ds_warp_sum(a * a);
    if ((i & 31) == 0) sw[i >> 5] = s;
    __syncthreads();
    if (i == 0) {
        float tt = 0.0f;
        for (int k = 0; k < (hd >> 5); ++k) tt += sw[k];
        sr = rsqrtf(tt / (float)hd + eps);
    }
    __syncthreads();

    a = a * sr * w[i];
    sv[i] = a;
    __syncthreads();

    if (apply_rope) {
        const int half = hd >> 1;
        const int j = i < half ? i : i - half;
        const float freq = powf(theta, -2.0f * (float)j / (float)hd);
        const float ang = (float)pos[t] * freq;
        float c, sn;
        sincosf(ang, &sn, &c);
        const float x0 = sv[j];
        const float x1 = sv[j + half];
        a = (i < half) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
    }
    v[i] = a;
}

// Quantize n FP32 activations into Q8_1 blocks (n multiple of 32).
__global__ void dspark_quantize_q8_1_kernel(
        const float * __restrict__ x,
        dspark_block_q8_1 * __restrict__ y,
        int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float xi = (i < n) ? x[i] : 0.0f;
    float amax = fabsf(xi);
    float sum  = xi;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask, 32));
        sum  += __shfl_xor_sync(0xffffffff, sum, mask, 32);
    }
    const float d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
    if (i >= n) return;
    y[i / DSPARK_QK8_1].qs[i % DSPARK_QK8_1] = q;
    if ((i & 31) == 0) {
        y[i / DSPARK_QK8_1].ds = make_half2(__float2half(d), __float2half(sum));
    }
}

template <int rows_per_block, int ncols>
__launch_bounds__(rows_per_block * 32, 1)
__global__ void dspark_mmvq_q8_0_ncols_kernel(
        const block_q8_0 * __restrict__ w,
        const dspark_block_q8_1 * __restrict__ y,
        float * __restrict__ dst,
        int out_dim,
        int nblk) {
    constexpr int vdr = DSPARK_VDR_Q8_0;
    constexpr int tpsb = DSPARK_QI8_0 / vdr;
    constexpr int blocks_per_iter = vdr * 32 / DSPARK_QI8_0;

    const int row = blockIdx.x * rows_per_block + threadIdx.y;
    if (row >= out_dim) return;

    const block_q8_0 * __restrict__ rw = w + (size_t)row * nblk;
    const int kqs = vdr * (threadIdx.x % tpsb);
    float tmp[ncols];
#pragma unroll
    for (int c = 0; c < ncols; ++c) tmp[c] = 0.0f;

    for (int kbx = threadIdx.x / tpsb; kbx < nblk; kbx += blocks_per_iter) {
        const block_q8_0 *bw = rw + kbx;
#pragma unroll
        for (int c = 0; c < ncols; ++c) {
            tmp[c] += ds_vec_dot_q8_0_q8_1(bw, y + (size_t)c * nblk + kbx, kqs);
        }
    }
#pragma unroll
    for (int c = 0; c < ncols; ++c) {
        const float s = ds_warp_sum(tmp[c]);
        if (threadIdx.x == 0) dst[(size_t)c * out_dim + row] = s;
    }
}

static void ds_launch_quantize_q8_1(const float *x, dspark_block_q8_1 *xq8, int n, cudaStream_t s) {
    const int threads = 256;
    const int blocks  = (n + threads - 1) / threads;
    dspark_quantize_q8_1_kernel<<<blocks, threads, 0, s>>>(x, xq8, n);
    CUDA_CHECK_LAST();
}

static void ds_launch_mmvq_q8_0(
        const void *w,
        const dspark_block_q8_1 *xq8,
        float *dst,
        int out_dim,
        int in_dim,
        int ncols,
        cudaStream_t s) {
    const int nblk = in_dim / QK8_0;
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
    const block_q8_0 *wq = (const block_q8_0 *)w;
    switch (ncols) {
        case 1: dspark_mmvq_q8_0_ncols_kernel<RPB, 1><<<grid, block, 0, s>>>(wq, xq8, dst, out_dim, nblk); break;
        case 2: dspark_mmvq_q8_0_ncols_kernel<RPB, 2><<<grid, block, 0, s>>>(wq, xq8, dst, out_dim, nblk); break;
        case 3: dspark_mmvq_q8_0_ncols_kernel<RPB, 3><<<grid, block, 0, s>>>(wq, xq8, dst, out_dim, nblk); break;
        case 4: dspark_mmvq_q8_0_ncols_kernel<RPB, 4><<<grid, block, 0, s>>>(wq, xq8, dst, out_dim, nblk); break;
        case 5: dspark_mmvq_q8_0_ncols_kernel<RPB, 5><<<grid, block, 0, s>>>(wq, xq8, dst, out_dim, nblk); break;
        case 6: dspark_mmvq_q8_0_ncols_kernel<RPB, 6><<<grid, block, 0, s>>>(wq, xq8, dst, out_dim, nblk); break;
        case 7: dspark_mmvq_q8_0_ncols_kernel<RPB, 7><<<grid, block, 0, s>>>(wq, xq8, dst, out_dim, nblk); break;
        case 8: dspark_mmvq_q8_0_ncols_kernel<RPB, 8><<<grid, block, 0, s>>>(wq, xq8, dst, out_dim, nblk); break;
        default: break;
    }
    CUDA_CHECK_LAST();
}

// Fused ctx_mix + RMSNorm for all drafter layers (blockIdx.x < n_layer) and markov_ctx (blockIdx.x == n_layer).
// grid: (n_layer + 1, m), block: 256.
__global__ void dspark_ctx_mix_norm_kernel(
        const float * __restrict__ taps,           // [m, n_taps, dim]
        const float *const * __restrict__ mix_w,   // [n_layer + 1] -> [n_taps]
        const float *const * __restrict__ norm_w,  // [n_layer + 1] -> [dim]
        const int * __restrict__ frnn_slots,       // [m]
        float * __restrict__ layer_out,            // [n_layer, m, dim]
        float * __restrict__ frnn_ring,            // [DSPARK_FRNN_RING, dim]
        int m,
        int n_layer,
        int n_taps,
        int dim,
        float eps) {
    const int idx = blockIdx.x; // 0..n_layer-1: layer, n_layer: markov_ctx
    const int t   = blockIdx.y;
    const float *mw = mix_w[idx];
    const float *nw = norm_w[idx];
    const float *tp = taps + (size_t)t * n_taps * dim;

    float *dst = (idx < n_layer)
        ? (layer_out + ((size_t)idx * m + t) * dim)
        : (frnn_ring + (size_t)frnn_slots[t] * dim);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < n_taps; ++k) {
            acc = fmaf(mw[k], tp[(size_t)k * dim + i], acc);
        }
        dst[i] = acc;
        ss += acc * acc;
    }

    __shared__ float sh[8];
    ss = ds_warp_sum(ss);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tt = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tt += sh[w];
        sh[0] = rsqrtf(tt / (float)dim + eps);
    }
    __syncthreads();

    const float r = sh[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = dst[i] * r * nw[i];
    }
}

// Store injected K_ctx / V_ctx rows (F32 [m][kvd]) into F16 ring at pos[t] % cap.
__global__ void dspark_kv_store_kernel(
        __half * __restrict__ kc,
        __half * __restrict__ vc,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const int * __restrict__ pos,
        int kvd,
        int cap) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kvd) return;
    const size_t slot = (size_t)(pos[t] % cap) * kvd;
    kc[slot + i] = __float2half(k[(size_t)t * kvd + i]);
    vc[slot + i] = __float2half(v[(size_t)t * kvd + i]);
}

// Non-causal GQA attention with warp-parallel online softmax (constant shared memory, arbitrary n_ctx).
// Grid: (n_kv, T), Block: 128 (4 warps). Supports G = n_head / n_kv <= 4 and hd == 128.
__global__ void dspark_attn_gqa_kernel(
        const float * __restrict__ q,
        const __half * __restrict__ kc,
        const __half * __restrict__ vc,
        const float * __restrict__ kblk,
        const float * __restrict__ vblk,
        const int * __restrict__ ctx_slots,
        const int * __restrict__ d_n_ctx,
        int T,
        int nh,
        int nkv,
        int hd,
        float scale,
        float * __restrict__ out) {
    const int kvh = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31

    const int G = nh / nkv; // 3 for Inkling2 DSpark
    const int kvd = nkv * hd;
    const int h0 = kvh * G;
    const int n_ctx = *d_n_ctx;
    const int L = n_ctx + T;

    __shared__ float sq[4][128];
    __shared__ float smem_m[4][4];
    __shared__ float smem_l[4][4];
    __shared__ float smem_o[4][4][128];

    for (int g = 0; g < G; ++g) {
        sq[g][tid] = q[((size_t)t * nh + h0 + g) * hd + tid];
    }
    __syncthreads();

    float m[4], l[4], acc[4][4];
    for (int g = 0; g < 4; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
    }

    for (int k = warp; k < L; k += 4) {
        float2 kv0, kv1;
        if (k < n_ctx) {
            const half2 *kr2 = reinterpret_cast<const half2 *>(kc + (size_t)ctx_slots[k] * kvd + kvh * hd);
            kv0 = __half22float2(kr2[lane]);
            kv1 = __half22float2(kr2[lane + 32]);
        } else {
            const float2 *kr2 = reinterpret_cast<const float2 *>(kblk + (size_t)(k - n_ctx) * kvd + kvh * hd);
            kv0 = kr2[lane];
            kv1 = kr2[lane + 32];
        }
        const int d0 = lane * 2;
        const int d1 = (lane + 32) * 2;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        s0 = sq[0][d0] * kv0.x + sq[0][d0 + 1] * kv0.y + sq[0][d1] * kv1.x + sq[0][d1 + 1] * kv1.y;
        if (G > 1) s1 = sq[1][d0] * kv0.x + sq[1][d0 + 1] * kv0.y + sq[1][d1] * kv1.x + sq[1][d1 + 1] * kv1.y;
        if (G > 2) s2 = sq[2][d0] * kv0.x + sq[2][d0 + 1] * kv0.y + sq[2][d1] * kv1.x + sq[2][d1 + 1] * kv1.y;
        if (G > 3) s3 = sq[3][d0] * kv0.x + sq[3][d0 + 1] * kv0.y + sq[3][d1] * kv1.x + sq[3][d1 + 1] * kv1.y;

        s0 = ds_warp_sum(s0) * scale;
        if (G > 1) s1 = ds_warp_sum(s1) * scale;
        if (G > 2) s2 = ds_warp_sum(s2) * scale;
        if (G > 3) s3 = ds_warp_sum(s3) * scale;

        float2 vv0, vv1;
        if (k < n_ctx) {
            const half2 *vr2 = reinterpret_cast<const half2 *>(vc + (size_t)ctx_slots[k] * kvd + kvh * hd);
            vv0 = __half22float2(vr2[lane]);
            vv1 = __half22float2(vr2[lane + 32]);
        } else {
            const float2 *vr2 = reinterpret_cast<const float2 *>(vblk + (size_t)(k - n_ctx) * kvd + kvh * hd);
            vv0 = vr2[lane];
            vv1 = vr2[lane + 32];
        }

        const float sc[4] = { s0, s1, s2, s3 };
        for (int g = 0; g < G; ++g) {
            const float sg = sc[g];
            const float m_new = fmaxf(m[g], sg);
            const float alpha = (m[g] > -INFINITY) ? expf(m[g] - m_new) : 0.0f;
            const float p = expf(sg - m_new);
            l[g] = l[g] * alpha + p;
            m[g] = m_new;
            acc[g][0] = acc[g][0] * alpha + p * vv0.x;
            acc[g][1] = acc[g][1] * alpha + p * vv0.y;
            acc[g][2] = acc[g][2] * alpha + p * vv1.x;
            acc[g][3] = acc[g][3] * alpha + p * vv1.y;
        }
    }

    const int d0 = lane * 2;
    const int d1 = (lane + 32) * 2;
    for (int g = 0; g < G; ++g) {
        if (lane == 0) {
            smem_m[warp][g] = m[g];
            smem_l[warp][g] = l[g];
        }
        smem_o[warp][g][d0]     = acc[g][0];
        smem_o[warp][g][d0 + 1] = acc[g][1];
        smem_o[warp][g][d1]     = acc[g][2];
        smem_o[warp][g][d1 + 1] = acc[g][3];
    }
    __syncthreads();

    for (int g = 0; g < G; ++g) {
        float m_all = -INFINITY;
        for (int w = 0; w < 4; ++w) {
            if (smem_l[w][g] > 0.0f) m_all = fmaxf(m_all, smem_m[w][g]);
        }
        float l_all = 0.0f;
        float o_all = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (smem_l[w][g] > 0.0f) {
                const float fac = expf(smem_m[w][g] - m_all);
                l_all += smem_l[w][g] * fac;
                o_all += smem_o[w][g][tid] * fac;
            }
        }
        out[((size_t)t * nh + h0 + g) * hd + tid] = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
    }
}

__global__ void dspark_silu_mul_quant_kernel(
        const float * __restrict__ g,
        const float * __restrict__ u,
        dspark_block_q8_1 * __restrict__ xq,
        int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float xi = 0.0f;
    if (i < n) {
        const float a = g[i];
        xi = (a / (1.0f + expf(-a))) * u[i];
    }
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask, 32));
        sum  += __shfl_xor_sync(0xffffffff, sum, mask, 32);
    }
    const float d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
    if (i >= n) return;
    xq[i / DSPARK_QK8_1].qs[i % DSPARK_QK8_1] = q;
    if ((i & 31) == 0) xq[i / DSPARK_QK8_1].ds = make_half2(__float2half(d), __float2half(sum));
}

__global__ void dspark_add_vec_kernel(float * __restrict__ y, const float * __restrict__ a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a[i];
}

// Joint projection: joint[r] = dot(W[r], [state(R) | w1_prev(R) | hidden_i(D) | frnn(D)]) + bias[r]
// W is [in_dim = 2*R + 2*D, out_dim = 3*R] BF16. Grid: (3*R)/4, Block: (32, 4).
__global__ void dspark_joint_proj_kernel(
        const uint16_t * __restrict__ w,
        const float * __restrict__ b,
        const float * __restrict__ state,
        const float * __restrict__ w1_prev,
        const float * __restrict__ hidden_i,
        const float * __restrict__ frnn,
        float * __restrict__ out,
        int rank,
        int dim,
        int out_dim) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const int in_dim = 2 * rank + 2 * dim;
    const uint16_t * __restrict__ rw = w + (size_t)row * in_dim;

    float sum = 0.0f;
    for (int j = lane; j < rank; j += 32) {
        sum = fmaf(ds_bf16_f32(rw[j]), state[j], sum);
        sum = fmaf(ds_bf16_f32(rw[rank + j]), w1_prev[j], sum);
    }
    const int off_h = 2 * rank;
    const int off_f = 2 * rank + dim;
    for (int j = lane; j < dim; j += 32) {
        sum = fmaf(ds_bf16_f32(rw[off_h + j]), hidden_i[j], sum);
        sum = fmaf(ds_bf16_f32(rw[off_f + j]), frnn[j], sum);
    }
    sum = ds_warp_sum(sum);
    if (lane == 0) {
        out[row] = sum + (b ? b[row] : 0.0f);
    }
}

// GRU state update: gate = sigmoid(c0), cand = tanh(c1), state = cand + gate*(state - cand), markov = tanh(c2).
__global__ void dspark_gru_update_kernel(
        const float * __restrict__ joint,
        float * __restrict__ state,
        float * __restrict__ markov,
        int rank) {
    const int j = threadIdx.x;
    if (j >= rank) return;
    const float g = 1.0f / (1.0f + expf(-joint[j]));
    const float c = tanhf(joint[rank + j]);
    state[j] = c + g * (state[j] - c);
    markov[j] = tanhf(joint[2 * rank + j]);
}

// Fused markov_w2 (BF16 [256, V]) @ markov[256] + bias[V] + base_logits[V] -> softcap -> block argmax + logsumexp.
// Requires rank == 256. Each block has 8 warps (256 threads), 1 warp per vocab row.
__global__ void dspark_w2_softcap_argmax_p1_kernel(
        const uint16_t * __restrict__ w2,
        const float * __restrict__ bias,
        const float * __restrict__ base_logits,
        const float * __restrict__ markov,
        float * __restrict__ block_max,
        int   * __restrict__ block_idx,
        float * __restrict__ block_lse,
        int vocab_u,
        float softcap) {
    __shared__ float sm[256];
    const int tid = threadIdx.y * 32 + threadIdx.x; // 0..255
    sm[tid] = markov[tid];
    __syncthreads();

    const int row  = blockIdx.x * 8 + threadIdx.y;
    const int lane = threadIdx.x;

    float val = -INFINITY;
    if (row < vocab_u) {
        const uint4 v = reinterpret_cast<const uint4 *>(w2 + (size_t)row * 256)[lane];
        const float *m = sm + lane * 8;
        float dot = 0.0f;
        dot = fmaf(__uint_as_float((v.x & 0xFFFFu) << 16), m[0], dot);
        dot = fmaf(__uint_as_float(v.x & 0xFFFF0000u),     m[1], dot);
        dot = fmaf(__uint_as_float((v.y & 0xFFFFu) << 16), m[2], dot);
        dot = fmaf(__uint_as_float(v.y & 0xFFFF0000u),     m[3], dot);
        dot = fmaf(__uint_as_float((v.z & 0xFFFFu) << 16), m[4], dot);
        dot = fmaf(__uint_as_float(v.z & 0xFFFF0000u),     m[5], dot);
        dot = fmaf(__uint_as_float((v.w & 0xFFFFu) << 16), m[6], dot);
        dot = fmaf(__uint_as_float(v.w & 0xFFFF0000u),     m[7], dot);
        dot = ds_warp_sum(dot);
        if (lane == 0) {
            float z = base_logits[row] + dot + (bias ? bias[row] : 0.0f);
            if (softcap > 0.0f) {
                z = softcap * tanhf(z / softcap);
            }
            val = z;
        }
    }

    __shared__ float s_max[8];
    __shared__ int   s_idx[8];
    if (lane == 0) {
        s_max[threadIdx.y] = val;
        s_idx[threadIdx.y] = (row < vocab_u) ? row : 0;
    }
    __syncthreads();

    if (tid == 0) {
        float gm = s_max[0];
        int   gi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_max[w] > gm || (s_max[w] == gm && s_idx[w] < gi)) {
                gm = s_max[w];
                gi = s_idx[w];
            }
        }
        float lse = 0.0f;
        if (isfinite(gm)) {
            for (int w = 0; w < 8; ++w) {
                if (s_max[w] > -INFINITY) {
                    lse += expf(s_max[w] - gm);
                }
            }
        }
        block_max[blockIdx.x] = gm;
        block_idx[blockIdx.x] = gi;
        if (block_lse) block_lse[blockIdx.x] = lse;
    }
}

__global__ void dspark_argmax_p2_kernel(
        const float * __restrict__ block_max,
        const int * __restrict__ block_idx,
        const float * __restrict__ block_lse,
        dspark_step_res_t * __restrict__ step_res,
        int n_blocks) {
    float mv = -INFINITY;
    int   mi = 0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        const float v = block_max[i];
        const int idx = block_idx[i];
        if (v > mv || (v == mv && idx < mi)) {
            mv = v;
            mi = idx;
        }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, mv, mask, 32);
        const int   oi = __shfl_xor_sync(0xffffffff, mi, mask, 32);
        if (ov > mv || (ov == mv && oi < mi)) {
            mv = ov;
            mi = oi;
        }
    }
    __shared__ float s_max[8];
    __shared__ int   s_idx[8];
    __shared__ float s_gm;
    __shared__ int   s_gi;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_max[warp] = mv;
        s_idx[warp] = mi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float gm = s_max[0];
        int   gi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_max[w] > gm || (s_max[w] == gm && s_idx[w] < gi)) {
                gm = s_max[w];
                gi = s_idx[w];
            }
        }
        s_gm = gm;
        s_gi = gi;
    }
    __syncthreads();

    const float gm = s_gm;
    float lse = 0.0f;
    if (block_lse && isfinite(gm)) {
        for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
            const float bm = block_max[i];
            if (bm > -INFINITY) {
                lse += block_lse[i] * expf(bm - gm);
            }
        }
    }
    lse = ds_warp_sum(lse);
    if (lane == 0) s_max[warp] = lse;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total_lse = 0.0f;
        for (int w = 0; w < 8; ++w) total_lse += s_max[w];
        float conf = (total_lse > 0.0f) ? (1.0f / total_lse) : 0.0f;
        if (conf > 1.0f) conf = 1.0f;
        if (conf < 0.0f) conf = 0.0f;
        step_res->tok  = (int32_t)s_gi;
        step_res->conf = conf;
    }
}

// -----------------------------------------------------------------------------
// Context injection & Block forward
// -----------------------------------------------------------------------------
static void ds_inject(cudaStream_t s) {
    if (!g_ds.active || g_ds.n_pend == 0) return;
    const int dim    = g_ds.dim;
    const int kv_dim = g_ds.n_kv * g_ds.hd;

    for (int b0 = 0; b0 < g_ds.n_pend; b0 += 8) {
        const int m = (g_ds.n_pend - b0 < 8) ? (g_ds.n_pend - b0) : 8;
        for (int j = 0; j < m; ++j) {
            const int p = g_ds.pend_pos[b0 + j];
            g_ds.h_inj_pos[j]    = p;
            g_ds.h_frnn_slots[j] = p % DSPARK_FRNN_RING;
        }
        CUDA_CHECK(cudaMemcpyAsync(g_ds.d_inj_pos, g_ds.h_inj_pos, (size_t)m * sizeof(int), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(g_ds.d_frnn_slots, g_ds.h_frnn_slots, (size_t)m * sizeof(int), cudaMemcpyHostToDevice, s));

        dspark_ctx_mix_norm_kernel<<<dim3(g_ds.n_layer + 1, m), 256, 0, s>>>(
            g_ds.d_pend + (size_t)b0 * g_ds.n_taps * dim,
            g_ds.d_ctx_mix_ptrs,
            g_ds.d_ctx_norm_ptrs,
            g_ds.d_frnn_slots,
            g_ds.d_ctx_cur,
            g_ds.d_frnn_ring,
            m, g_ds.n_layer, g_ds.n_taps, dim, g_ds.eps);
        CUDA_CHECK_LAST();

        for (int il = 0; il < g_ds.n_layer; ++il) {
            const dspark_layer_t *L = &g_ds.L[il];
            const float *cur_il = g_ds.d_ctx_cur + (size_t)il * m * dim;
            ds_launch_quantize_q8_1(cur_il, g_ds.d_xq8, m * dim, s);
            ds_launch_mmvq_q8_0(L->attn_k_ctx, g_ds.d_xq8, g_ds.d_kblk, kv_dim, dim, m, s);
            ds_launch_mmvq_q8_0(L->attn_v_ctx, g_ds.d_xq8, g_ds.d_vblk, kv_dim, dim, m, s);
            dspark_headnorm_rope_neox_kernel<<<dim3(g_ds.n_kv, m), g_ds.hd, 0, s>>>(
                g_ds.d_kblk, L->attn_k_ctx_norm, g_ds.d_inj_pos, g_ds.n_kv, g_ds.hd, g_ds.eps, g_ds.theta, 1);
            CUDA_CHECK_LAST();
            dspark_kv_store_kernel<<<dim3((kv_dim + 255) / 256, m), 256, 0, s>>>(
                g_ds.kc[il], g_ds.vc[il], g_ds.d_kblk, g_ds.d_vblk, g_ds.d_inj_pos, kv_dim, g_ds.kv_cap[il]);
            CUDA_CHECK_LAST();
        }

        if (b0 + 8 < g_ds.n_pend) {
            CUDA_CHECK(cudaStreamSynchronize(s));
        }
        for (int j = 0; j < m; ++j) {
            const int p = g_ds.pend_pos[b0 + j];
            g_ds.ring_pos_swa[p % g_ds.swa_window] = p;
            g_ds.ring_pos_full[p % g_ds.max_ctx]   = p;
            g_ds.frnn_pos[p % DSPARK_FRNN_RING]    = p;
            if (p + 1 > g_ds.ctx_hi) g_ds.ctx_hi = p + 1;
        }
    }
    g_ds.n_pend = 0;
}

static void ds_block_graph_body(int k, cudaStream_t s) {
    const int T       = k + 1;
    const int dim     = g_ds.dim;
    const int q_dim   = g_ds.n_head * g_ds.hd;
    const int kv_dim  = g_ds.n_kv * g_ds.hd;
    const int ffn_dim = g_ds.ffn_dim;
    const int vocab_u = g_ds.vocab_draft;
    const float kq_scale = 1.0f / sqrtf((float)g_ds.hd);

    // Anchor RMSNorm (slot 0: d_xn -> d_x) + mask embeddings (slots 1..k)
    dspark_rmsnorm_kernel<<<1, 256, 0, s>>>(g_ds.d_xn, g_ds.tok_embd_norm, g_ds.d_x, dim, g_ds.eps);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemcpyAsync(g_ds.d_x + dim, g_ds.mask_embd, (size_t)k * dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, s));

    for (int il = 0; il < g_ds.n_layer; ++il) {
        const dspark_layer_t *L = &g_ds.L[il];
        dspark_rmsnorm_kernel<<<T, 256, 0, s>>>(g_ds.d_x, L->attn_norm, g_ds.d_xn, dim, g_ds.eps);
        CUDA_CHECK_LAST();

        ds_launch_quantize_q8_1(g_ds.d_xn, g_ds.d_xq8, T * dim, s);
        ds_launch_mmvq_q8_0(L->attn_q, g_ds.d_xq8, g_ds.d_q,    q_dim,  dim, T, s);
        ds_launch_mmvq_q8_0(L->attn_k, g_ds.d_xq8, g_ds.d_kblk, kv_dim, dim, T, s);
        ds_launch_mmvq_q8_0(L->attn_v, g_ds.d_xq8, g_ds.d_vblk, kv_dim, dim, T, s);

        dspark_headnorm_rope_neox_kernel<<<dim3(g_ds.n_head, T), g_ds.hd, 0, s>>>(
            g_ds.d_q, L->attn_q_norm, g_ds.d_block_pos, g_ds.n_head, g_ds.hd, g_ds.eps, g_ds.theta, 1);
        CUDA_CHECK_LAST();
        dspark_headnorm_rope_neox_kernel<<<dim3(g_ds.n_kv, T), g_ds.hd, 0, s>>>(
            g_ds.d_kblk, L->attn_k_norm, g_ds.d_block_pos, g_ds.n_kv, g_ds.hd, g_ds.eps, g_ds.theta, 1);
        CUDA_CHECK_LAST();

        const int *d_slots = L->is_swa ? g_ds.d_slots_swa : g_ds.d_slots_full;
        const int *d_n_ctx = L->is_swa ? g_ds.d_n_ctx_swa : g_ds.d_n_ctx_full;
        dspark_attn_gqa_kernel<<<dim3(g_ds.n_kv, T), 128, 0, s>>>(
            g_ds.d_q, g_ds.kc[il], g_ds.vc[il], g_ds.d_kblk, g_ds.d_vblk,
            d_slots, d_n_ctx, T, g_ds.n_head, g_ds.n_kv, g_ds.hd, kq_scale, g_ds.d_att);
        CUDA_CHECK_LAST();

        ds_launch_quantize_q8_1(g_ds.d_att, g_ds.d_xq8, T * q_dim, s);
        ds_launch_mmvq_q8_0(L->attn_output, g_ds.d_xq8, g_ds.d_t1, dim, q_dim, T, s);
        dspark_add_vec_kernel<<<(T * dim + 255) / 256, 256, 0, s>>>(g_ds.d_x, g_ds.d_t1, T * dim);
        CUDA_CHECK_LAST();

        dspark_rmsnorm_kernel<<<T, 256, 0, s>>>(g_ds.d_x, L->ffn_norm, g_ds.d_xn, dim, g_ds.eps);
        CUDA_CHECK_LAST();
        ds_launch_quantize_q8_1(g_ds.d_xn, g_ds.d_xq8, T * dim, s);
        ds_launch_mmvq_q8_0(L->ffn_gate, g_ds.d_xq8, g_ds.d_ffg, ffn_dim, dim, T, s);
        ds_launch_mmvq_q8_0(L->ffn_up,   g_ds.d_xq8, g_ds.d_ffu, ffn_dim, dim, T, s);
        dspark_silu_mul_quant_kernel<<<(T * ffn_dim + 255) / 256, 256, 0, s>>>(
            g_ds.d_ffg, g_ds.d_ffu, g_ds.d_xq8, T * ffn_dim);
        CUDA_CHECK_LAST();
        ds_launch_mmvq_q8_0(L->ffn_down, g_ds.d_xq8, g_ds.d_t1, dim, ffn_dim, T, s);
        dspark_add_vec_kernel<<<(T * dim + 255) / 256, 256, 0, s>>>(g_ds.d_x, g_ds.d_t1, T * dim);
        CUDA_CHECK_LAST();
    }

    // Final output norm -> hidden[0..k], and LM head on slots 1..k (sample_from_anchor == false)
    dspark_rmsnorm_kernel<<<T, 256, 0, s>>>(g_ds.d_x, g_ds.out_norm, g_ds.d_hidden, dim, g_ds.eps);
    CUDA_CHECK_LAST();

    const int n_pred = g_ds.sample_from_anchor ? T : k;
    const float *pred_hidden = g_ds.sample_from_anchor ? g_ds.d_hidden : (g_ds.d_hidden + dim);
    ds_launch_quantize_q8_1(pred_hidden, g_ds.d_xq8, n_pred * dim, s);
    inkling2_mat_vec_q8_0_q8_1_ncols_stream(
        g_ds.target->output.dev, g_ds.d_xq8, g_ds.d_base_logits, dim, vocab_u, n_pred, s);

    CUDA_CHECK(cudaMemsetAsync(g_ds.d_state, 0, (size_t)g_ds.rank * sizeof(float), s));
}

// -----------------------------------------------------------------------------
// Public C API
// -----------------------------------------------------------------------------
extern "C" int inkling2_dspark_init(
        const char *gguf_path,
        const inkling2_model_t *target,
        int max_ctx,
        cudaStream_t stream) {
    if (!gguf_path || !*gguf_path || !target || !target->output.dev) {
        fprintf(stderr, "[DSPARK] ERROR: invalid init arguments or target not GPU-prepared\n");
        return -1;
    }
    if (g_ds.active) {
        inkling2_dspark_free();
    }
    memset(&g_ds, 0, sizeof(g_ds));

    g_ds.gguf = tuff_gguf_parse_file(gguf_path);
    if (!g_ds.gguf) {
        fprintf(stderr, "[DSPARK] ERROR: failed to parse GGUF %s\n", gguf_path);
        return -1;
    }
    g_ds.target = target;
    g_ds.stream = stream;

    g_ds.n_layer    = (int)tuff_gguf_get_kv_u32(g_ds.gguf, "dflash.block_count", 3);
    g_ds.dim        = (int)tuff_gguf_get_kv_u32(g_ds.gguf, "dflash.embedding_length", 2304);
    g_ds.ffn_dim    = (int)tuff_gguf_get_kv_u32(g_ds.gguf, "dflash.feed_forward_length", 9216);
    g_ds.n_head     = (int)tuff_gguf_get_kv_u32(g_ds.gguf, "dflash.attention.head_count", 24);
    g_ds.n_kv       = (int)tuff_gguf_get_kv_u32(g_ds.gguf, "dflash.attention.head_count_kv", 8);
    g_ds.hd         = (int)tuff_gguf_get_kv_u32(g_ds.gguf, "dflash.attention.key_length", 128);
    const int v_len = (int)tuff_gguf_get_kv_u32(g_ds.gguf, "dflash.attention.value_length", g_ds.hd);
    g_ds.n_rot      = (int)tuff_gguf_get_kv_u32(g_ds.gguf, "dflash.rope.dimension_count", g_ds.hd);
    g_ds.theta      = tuff_gguf_get_kv_f32(g_ds.gguf, "dflash.rope.freq_base", 1e6f);
    g_ds.eps        = tuff_gguf_get_kv_f32(g_ds.gguf, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    g_ds.swa_window = (int)tuff_gguf_get_kv_u32(g_ds.gguf, "dflash.attention.sliding_window", 1025);
    g_ds.softcap    = tuff_gguf_get_kv_f32(g_ds.gguf, "dflash.final_logit_softcapping", 30.0f);
    g_ds.block_size = (int)tuff_gguf_get_kv_u32(g_ds.gguf, "dflash.block_size", 8);
    g_ds.sample_from_anchor = ds_get_bool("dflash.sample_from_anchor", 0);
    g_ds.has_markov_context = ds_get_bool("dflash.has_markov_context", 1);
    g_ds.max_ctx    = (max_ctx > 0) ? max_ctx : 4096;

    const gguf_kv_t *tl = tuff_gguf_get_kv(g_ds.gguf, "dflash.target_layers");
    if (tl && tl->type == GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < tl->val.arr.len && g_ds.n_taps < DSPARK_MAX_TAPS; ++i) {
            int v = (tl->val.arr.item_type == GGUF_TYPE_UINT32 || tl->val.arr.item_type == GGUF_TYPE_INT32)
                    ? ((const int32_t *)tl->val.arr.data)[i]
                    : (int)((const int64_t *)tl->val.arr.data)[i];
            g_ds.target_layers[g_ds.n_taps++] = v;
        }
    }

    if (g_ds.n_layer <= 0 || g_ds.n_layer > DSPARK_MAX_LAYERS ||
        g_ds.dim != (int)target->embedding_length ||
        g_ds.hd != 128 || v_len != 128 || g_ds.n_rot != 128 ||
        g_ds.n_head / g_ds.n_kv > 4 || (g_ds.n_head % g_ds.n_kv) != 0 ||
        g_ds.block_size < 2 || g_ds.block_size > DSPARK_BLOCK_MAX ||
        g_ds.n_taps <= 0 || g_ds.n_taps > DSPARK_MAX_TAPS ||
        !g_ds.has_markov_context) {
        fprintf(stderr, "[DSPARK] ERROR: unsupported geometry (layers=%d, dim=%d, hd=%d, block=%d, taps=%d)\n",
                g_ds.n_layer, g_ds.dim, g_ds.hd, g_ds.block_size, g_ds.n_taps);
        inkling2_dspark_free();
        return -1;
    }

    const gguf_kv_t *swa_pat = tuff_gguf_get_kv(g_ds.gguf, "dflash.attention.sliding_window_pattern");
    for (int il = 0; il < g_ds.n_layer; ++il) {
        if (swa_pat && swa_pat->type == GGUF_TYPE_ARRAY && (uint64_t)il < swa_pat->val.arr.len) {
            g_ds.L[il].is_swa = (((const uint8_t *)swa_pat->val.arr.data)[il] != 0) ? 1 : 0;
        } else {
            g_ds.L[il].is_swa = (g_ds.swa_window > 0) ? 1 : 0;
        }
    }

    // Check markov_w1 (kept in host mmap RAM)
    const gguf_tensor_info_t *t_w1 = ds_req_tensor("markov_w1.weight");
    if (!t_w1 || (ggml_type_t)t_w1->type != GGML_TYPE_BF16 || t_w1->dims[0] != 256) {
        fprintf(stderr, "[DSPARK] ERROR: invalid markov_w1.weight (expected BF16 [256, V])\n");
        inkling2_dspark_free();
        return -1;
    }
    g_ds.rank        = (int)t_w1->dims[0];
    g_ds.vocab_draft = (int)t_w1->dims[1];
    g_ds.markov_w1_host = (const uint16_t *)(g_ds.gguf->tensor_data_blob + t_w1->offset);

    if (g_ds.vocab_draft <= 0 || (uint32_t)g_ds.vocab_draft > target->vocab_size_unpadded) {
        fprintf(stderr, "[DSPARK] ERROR: vocab_draft=%d exceeds target vocab_size_unpadded=%u\n",
                g_ds.vocab_draft, target->vocab_size_unpadded);
        inkling2_dspark_free();
        return -1;
    }

    // Upload weights to GPU
    size_t vram_bytes = 0;
    int ok = 1;
#define LOAD_T(dst, name, type) do { \
    const void *_p = ds_upload_tensor((name), (type), &vram_bytes); \
    if (!_p) ok = 0; \
    (dst) = (decltype(dst))_p; \
} while (0)

    LOAD_T(g_ds.tok_embd_norm,   "token_embd_norm.weight",  GGML_TYPE_F32);
    LOAD_T(g_ds.mask_embd,       "mask_embd.weight",        GGML_TYPE_F32);
    LOAD_T(g_ds.out_norm,        "output_norm.weight",      GGML_TYPE_F32);
    LOAD_T(g_ds.markov_ctx_mix,  "markov_ctx_mix.weight",   GGML_TYPE_F32);
    LOAD_T(g_ds.markov_ctx_norm, "markov_ctx_norm.weight",  GGML_TYPE_F32);
    LOAD_T(g_ds.markov_w2_w,     "markov_w2.weight",        GGML_TYPE_BF16);
    LOAD_T(g_ds.markov_w2_b,     "markov_w2.bias",          GGML_TYPE_F32);
    LOAD_T(g_ds.joint_proj_w,    "joint_proj.weight",       GGML_TYPE_BF16);
    LOAD_T(g_ds.joint_proj_b,    "joint_proj.bias",         GGML_TYPE_F32);

    char nm[128];
    const float *h_mix_ptrs[DSPARK_MAX_LAYERS + 1];
    const float *h_norm_ptrs[DSPARK_MAX_LAYERS + 1];

    for (int il = 0; il < g_ds.n_layer; ++il) {
        dspark_layer_t *L = &g_ds.L[il];
#define LOAD_L(field, suffix, type) do { \
    snprintf(nm, sizeof(nm), "blk.%d." suffix, il); \
    LOAD_T(L->field, nm, (type)); \
} while (0)
        LOAD_L(ctx_mix,         "ctx_mix.weight",         GGML_TYPE_F32);
        LOAD_L(ctx_norm,        "ctx_norm.weight",        GGML_TYPE_F32);
        LOAD_L(attn_k_ctx,      "attn_k_ctx.weight",      GGML_TYPE_Q8_0);
        LOAD_L(attn_k_ctx_norm, "attn_k_ctx_norm.weight", GGML_TYPE_F32);
        LOAD_L(attn_v_ctx,      "attn_v_ctx.weight",      GGML_TYPE_Q8_0);
        LOAD_L(attn_norm,       "attn_norm.weight",       GGML_TYPE_F32);
        LOAD_L(attn_q,          "attn_q.weight",          GGML_TYPE_Q8_0);
        LOAD_L(attn_k,          "attn_k.weight",          GGML_TYPE_Q8_0);
        LOAD_L(attn_v,          "attn_v.weight",          GGML_TYPE_Q8_0);
        LOAD_L(attn_q_norm,     "attn_q_norm.weight",     GGML_TYPE_F32);
        LOAD_L(attn_k_norm,     "attn_k_norm.weight",     GGML_TYPE_F32);
        LOAD_L(attn_output,     "attn_output.weight",     GGML_TYPE_Q8_0);
        LOAD_L(ffn_norm,        "ffn_norm.weight",        GGML_TYPE_F32);
        LOAD_L(ffn_gate,        "ffn_gate.weight",        GGML_TYPE_Q8_0);
        LOAD_L(ffn_up,          "ffn_up.weight",          GGML_TYPE_Q8_0);
        LOAD_L(ffn_down,        "ffn_down.weight",        GGML_TYPE_Q8_0);
#undef LOAD_L
        h_mix_ptrs[il]  = L->ctx_mix;
        h_norm_ptrs[il] = L->ctx_norm;
    }
#undef LOAD_T

    if (!ok) {
        inkling2_dspark_free();
        return -1;
    }

    h_mix_ptrs[g_ds.n_layer]  = g_ds.markov_ctx_mix;
    h_norm_ptrs[g_ds.n_layer] = g_ds.markov_ctx_norm;
    g_ds.d_ctx_mix_ptrs  = (const float **)ds_malloc_gpu((size_t)(g_ds.n_layer + 1) * sizeof(float *));
    g_ds.d_ctx_norm_ptrs = (const float **)ds_malloc_gpu((size_t)(g_ds.n_layer + 1) * sizeof(float *));
    CUDA_CHECK(cudaMemcpy((void *)g_ds.d_ctx_mix_ptrs, h_mix_ptrs,
                          (size_t)(g_ds.n_layer + 1) * sizeof(float *), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void *)g_ds.d_ctx_norm_ptrs, h_norm_ptrs,
                          (size_t)(g_ds.n_layer + 1) * sizeof(float *), cudaMemcpyHostToDevice));

    // Allocate KV caches
    const int kvd = g_ds.n_kv * g_ds.hd;
    for (int il = 0; il < g_ds.n_layer; ++il) {
        const int cap = g_ds.L[il].is_swa ? g_ds.swa_window : g_ds.max_ctx;
        g_ds.kv_cap[il] = cap;
        const size_t bytes = (size_t)cap * kvd * sizeof(__half);
        g_ds.kc[il] = (__half *)ds_malloc_gpu(bytes);
        g_ds.vc[il] = (__half *)ds_malloc_gpu(bytes);
        CUDA_CHECK(cudaMemset(g_ds.kc[il], 0, bytes));
        CUDA_CHECK(cudaMemset(g_ds.vc[il], 0, bytes));
        vram_bytes += 2 * bytes;
    }

    g_ds.ring_pos_swa  = (int *)malloc((size_t)g_ds.swa_window * sizeof(int));
    g_ds.ring_pos_full = (int *)malloc((size_t)g_ds.max_ctx    * sizeof(int));

    // Tap staging, pending & f_rnn buffers
    const int dim = g_ds.dim;
    const int T   = DSPARK_BLOCK_MAX;
    const int qd  = g_ds.n_head * g_ds.hd;

    g_ds.d_single_taps = (float *)ds_malloc_gpu((size_t)g_ds.n_taps * dim * sizeof(float));
    g_ds.d_stage_taps  = (float *)ds_malloc_gpu((size_t)DSPARK_STAGE_MAX * g_ds.n_taps * dim * sizeof(float));
    g_ds.d_pend        = (float *)ds_malloc_gpu((size_t)DSPARK_PEND_MAX * g_ds.n_taps * dim * sizeof(float));
    g_ds.d_frnn_ring   = (float *)ds_malloc_gpu((size_t)DSPARK_FRNN_RING * dim * sizeof(float));
    g_ds.d_ctx_cur     = (float *)ds_malloc_gpu((size_t)g_ds.n_layer * 8 * dim * sizeof(float));

    g_ds.d_x           = (float *)ds_malloc_gpu((size_t)T * dim * sizeof(float));
    g_ds.d_xn          = (float *)ds_malloc_gpu((size_t)T * dim * sizeof(float));
    g_ds.d_t1          = (float *)ds_malloc_gpu((size_t)T * dim * sizeof(float));
    g_ds.d_q           = (float *)ds_malloc_gpu((size_t)T * qd  * sizeof(float));
    g_ds.d_kblk        = (float *)ds_malloc_gpu((size_t)T * kvd * sizeof(float));
    g_ds.d_vblk        = (float *)ds_malloc_gpu((size_t)T * kvd * sizeof(float));
    g_ds.d_att         = (float *)ds_malloc_gpu((size_t)T * qd  * sizeof(float));
    g_ds.d_ffg         = (float *)ds_malloc_gpu((size_t)T * g_ds.ffn_dim * sizeof(float));
    g_ds.d_ffu         = (float *)ds_malloc_gpu((size_t)T * g_ds.ffn_dim * sizeof(float));
    g_ds.d_hidden      = (float *)ds_malloc_gpu((size_t)T * dim * sizeof(float));

    int xq_elems = g_ds.ffn_dim;
    if (qd > xq_elems) xq_elems = qd;
    if (dim > xq_elems) xq_elems = dim;
    g_ds.d_xq8 = (dspark_block_q8_1 *)ds_malloc_gpu((size_t)T * (xq_elems / DSPARK_QK8_1) * sizeof(dspark_block_q8_1));
    g_ds.d_base_logits = (float *)ds_malloc_gpu((size_t)T * g_ds.vocab_draft * sizeof(float));

    g_ds.d_state    = (float *)ds_malloc_gpu((size_t)g_ds.rank * sizeof(float));
    g_ds.d_w1_prev  = (float *)ds_malloc_gpu((size_t)g_ds.rank * sizeof(float));
    g_ds.d_joint    = (float *)ds_malloc_gpu((size_t)3 * g_ds.rank * sizeof(float));
    g_ds.d_markov   = (float *)ds_malloc_gpu((size_t)g_ds.rank * sizeof(float));
    const int n_arg_blk = (g_ds.vocab_draft + 7) / 8;
    g_ds.d_block_max = (float *)ds_malloc_gpu((size_t)n_arg_blk * sizeof(float));
    g_ds.d_block_idx = (int *)ds_malloc_gpu((size_t)n_arg_blk * sizeof(int));
    g_ds.d_block_lse = (float *)ds_malloc_gpu((size_t)n_arg_blk * sizeof(float));
    g_ds.d_step_res  = (dspark_step_res_t *)ds_malloc_gpu(sizeof(dspark_step_res_t));

    g_ds.d_inj_pos    = (int *)ds_malloc_gpu(8 * sizeof(int));
    g_ds.d_frnn_slots = (int *)ds_malloc_gpu(8 * sizeof(int));
    g_ds.d_block_pos  = (int *)ds_malloc_gpu((size_t)T * sizeof(int));
    g_ds.d_n_ctx_swa  = (int *)ds_malloc_gpu(sizeof(int));
    g_ds.d_n_ctx_full = (int *)ds_malloc_gpu(sizeof(int));
    g_ds.d_slots_swa  = (int *)ds_malloc_gpu((size_t)g_ds.swa_window * sizeof(int));
    g_ds.d_slots_full = (int *)ds_malloc_gpu((size_t)g_ds.max_ctx * sizeof(int));

    CUDA_CHECK(cudaMallocHost(&g_ds.h_emb,        (size_t)dim * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&g_ds.h_w1_prev,    (size_t)g_ds.rank * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&g_ds.h_step_res,   sizeof(dspark_step_res_t)));
    CUDA_CHECK(cudaMallocHost(&g_ds.h_inj_pos,    8 * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&g_ds.h_frnn_slots, 8 * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&g_ds.h_block_pos,  (size_t)(T + 2) * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&g_ds.h_slots_swa,  (size_t)g_ds.swa_window * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&g_ds.h_slots_full, (size_t)g_ds.max_ctx * sizeof(int)));

    CUDA_CHECK(cudaEventCreateWithFlags(&g_ds.ev_sync, cudaEventDisableTiming));

    const char *no_graphs = getenv("INKLING2_NO_GRAPHS");
    g_ds.use_graphs = !(no_graphs && *no_graphs && strcmp(no_graphs, "0") != 0);

    g_ds.active = 1;
    inkling2_dspark_reset();

    fprintf(stderr, "[DSPARK] Loaded %s: layers=%d, dim=%d, block=%d, swa=%d, max_ctx=%d, %.1f MiB VRAM (weights+KV)\n",
            gguf_path, g_ds.n_layer, g_ds.dim, g_ds.block_size, g_ds.swa_window, g_ds.max_ctx,
            (double)vram_bytes / (1024.0 * 1024.0));
    return 0;
}

extern "C" void inkling2_dspark_free(void) {
    if (g_ds.stream) {
        cudaStreamSynchronize(g_ds.stream);
    }
    for (int i = 0; i < DSPARK_BLOCK_MAX; ++i) {
        if (g_ds.graph_exec[i]) {
            cudaGraphExecDestroy(g_ds.graph_exec[i]);
            g_ds.graph_exec[i] = NULL;
        }
    }
    if (g_ds.ev_sync) {
        cudaEventDestroy(g_ds.ev_sync);
        g_ds.ev_sync = NULL;
    }
    for (int i = 0; i < g_ds.n_gpu_allocs; ++i) {
        if (g_ds.gpu_allocs[i]) cudaFree(g_ds.gpu_allocs[i]);
    }
    free(g_ds.gpu_allocs);
    free(g_ds.ring_pos_swa);
    free(g_ds.ring_pos_full);

    if (g_ds.h_emb)        cudaFreeHost(g_ds.h_emb);
    if (g_ds.h_w1_prev)    cudaFreeHost(g_ds.h_w1_prev);
    if (g_ds.h_step_res)   cudaFreeHost(g_ds.h_step_res);
    if (g_ds.h_inj_pos)    cudaFreeHost(g_ds.h_inj_pos);
    if (g_ds.h_frnn_slots) cudaFreeHost(g_ds.h_frnn_slots);
    if (g_ds.h_block_pos)  cudaFreeHost(g_ds.h_block_pos);
    if (g_ds.h_slots_swa)  cudaFreeHost(g_ds.h_slots_swa);
    if (g_ds.h_slots_full) cudaFreeHost(g_ds.h_slots_full);

    if (g_ds.gguf) tuff_gguf_free(g_ds.gguf);
    memset(&g_ds, 0, sizeof(g_ds));
}

extern "C" int inkling2_dspark_active(void) {
    return g_ds.active;
}

extern "C" void inkling2_dspark_reset(void) {
    if (!g_ds.active) return;
    for (int i = 0; i < g_ds.swa_window; ++i) g_ds.ring_pos_swa[i] = -1;
    for (int i = 0; i < g_ds.max_ctx; ++i)    g_ds.ring_pos_full[i] = -1;
    for (int i = 0; i < DSPARK_FRNN_RING; ++i) g_ds.frnn_pos[i] = -1;
    g_ds.ctx_hi = 0;
    g_ds.n_pend = 0;
}

extern "C" void inkling2_dspark_tap_single(int tap_idx, const float *d_vec, cudaStream_t stream) {
    if (!g_ds.active || !d_vec) return;
    if (tap_idx < 0 || tap_idx >= g_ds.n_taps) return;
    cudaStream_t s = stream ? stream : g_ds.stream;
    g_ds.last_tap_stream = s;
    CUDA_CHECK(cudaMemcpyAsync(g_ds.d_single_taps + (size_t)tap_idx * g_ds.dim, d_vec,
                               (size_t)g_ds.dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
}

extern "C" void inkling2_dspark_commit_single(int pos, cudaStream_t stream) {
    if (!g_ds.active || pos < 0) return;
    cudaStream_t s = stream ? stream : g_ds.stream;
    g_ds.last_tap_stream = s;
    if (g_ds.n_pend >= DSPARK_PEND_MAX) {
        ds_inject(s);
    }
    const size_t row_bytes = (size_t)g_ds.n_taps * g_ds.dim * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(g_ds.d_pend + (size_t)g_ds.n_pend * g_ds.n_taps * g_ds.dim,
                               g_ds.d_single_taps, row_bytes, cudaMemcpyDeviceToDevice, s));
    g_ds.pend_pos[g_ds.n_pend++] = pos;
    if (g_ds.n_pend >= DSPARK_PEND_MAX - 8) {
        ds_inject(s);
    }
}

extern "C" void inkling2_dspark_stage_tap(int col, int tap_idx, const float *d_vec, cudaStream_t stream) {
    if (!g_ds.active || !d_vec) return;
    if (col < 0 || col >= DSPARK_STAGE_MAX || tap_idx < 0 || tap_idx >= g_ds.n_taps) return;
    cudaStream_t s = stream ? stream : g_ds.stream;
    g_ds.last_tap_stream = s;
    CUDA_CHECK(cudaMemcpyAsync(g_ds.d_stage_taps + ((size_t)col * g_ds.n_taps + tap_idx) * g_ds.dim,
                               d_vec, (size_t)g_ds.dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
}

extern "C" void inkling2_dspark_commit_stage(int n_keep, int pos0, cudaStream_t stream) {
    if (!g_ds.active || n_keep <= 0 || pos0 < 0) return;
    if (n_keep > DSPARK_STAGE_MAX) n_keep = DSPARK_STAGE_MAX;
    cudaStream_t s = stream ? stream : g_ds.stream;
    g_ds.last_tap_stream = s;
    if (g_ds.n_pend + n_keep > DSPARK_PEND_MAX) {
        ds_inject(s);
    }
    const size_t copy_bytes = (size_t)n_keep * g_ds.n_taps * g_ds.dim * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(g_ds.d_pend + (size_t)g_ds.n_pend * g_ds.n_taps * g_ds.dim,
                               g_ds.d_stage_taps, copy_bytes, cudaMemcpyDeviceToDevice, s));
    for (int c = 0; c < n_keep; ++c) {
        g_ds.pend_pos[g_ds.n_pend++] = pos0 + c;
    }
    if (g_ds.n_pend >= DSPARK_PEND_MAX - 8) {
        ds_inject(s);
    }
}

extern "C" int inkling2_dspark_draft_ex(
        int32_t anchor_tok,
        int pos,
        int k_req,
        int32_t *out_tokens,
        float *out_confs,
        const float *min_cum_conf_stop) {
    if (!g_ds.active || !out_tokens || k_req <= 0 || pos <= 0) return 0;
    if (anchor_tok < 0 || (uint32_t)anchor_tok >= g_ds.target->vocab_size) return 0;

    int k = k_req;
    if (k > g_ds.block_size - 1) k = g_ds.block_size - 1;
    const int T   = k + 1;
    const int dim = g_ds.dim;
    cudaStream_t s = g_ds.stream;

    if (g_ds.last_tap_stream && g_ds.last_tap_stream != s) {
        CUDA_CHECK(cudaEventRecord(g_ds.ev_sync, g_ds.last_tap_stream));
        CUDA_CHECK(cudaStreamWaitEvent(s, g_ds.ev_sync, 0));
    }

    // Flush any pending context taps into KV cache + f_rnn ring
    ds_inject(s);

    // Verify f_rnn for the last committed token (pos - 1) is available
    const int frnn_slot = (pos - 1) % DSPARK_FRNN_RING;
    if (g_ds.frnn_pos[frnn_slot] != pos - 1) {
        return 0;
    }

    // Build context slot lists (block_uniform SWA: pos - p0 < swa_window)
    int n_ctx_swa = 0;
    int lo_swa = pos - (g_ds.swa_window - 1);
    if (lo_swa < 0) lo_swa = 0;
    for (int p = lo_swa; p < pos && p < g_ds.ctx_hi; ++p) {
        const int slot = p % g_ds.swa_window;
        if (g_ds.ring_pos_swa[slot] == p) {
            g_ds.h_slots_swa[n_ctx_swa++] = slot;
        }
    }

    int n_ctx_full = 0;
    int lo_full = pos - g_ds.max_ctx;
    if (lo_full < 0) lo_full = 0;
    for (int p = lo_full; p < pos && p < g_ds.ctx_hi; ++p) {
        const int slot = p % g_ds.max_ctx;
        if (g_ds.ring_pos_full[slot] == p) {
            g_ds.h_slots_full[n_ctx_full++] = slot;
        }
    }

    if (n_ctx_swa > 0) {
        CUDA_CHECK(cudaMemcpyAsync(g_ds.d_slots_swa, g_ds.h_slots_swa,
                                   (size_t)n_ctx_swa * sizeof(int), cudaMemcpyHostToDevice, s));
    }
    if (n_ctx_full > 0) {
        CUDA_CHECK(cudaMemcpyAsync(g_ds.d_slots_full, g_ds.h_slots_full,
                                   (size_t)n_ctx_full * sizeof(int), cudaMemcpyHostToDevice, s));
    }

    for (int t = 0; t < T; ++t) g_ds.h_block_pos[t] = pos + t;
    g_ds.h_block_pos[T + 0] = n_ctx_swa;
    g_ds.h_block_pos[T + 1] = n_ctx_full;
    CUDA_CHECK(cudaMemcpyAsync(g_ds.d_block_pos, g_ds.h_block_pos, (size_t)T * sizeof(int), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(g_ds.d_n_ctx_swa,  &g_ds.h_block_pos[T + 0], sizeof(int), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(g_ds.d_n_ctx_full, &g_ds.h_block_pos[T + 1], sizeof(int), cudaMemcpyHostToDevice, s));

    // Anchor token embedding -> slot 0 of d_xn (unnormed; block graph applies tok_embd_norm -> d_x)
    const inkling2_tensor_t *te = &g_ds.target->tok_embd;
    if (te->dev != NULL && (ggml_type_t)te->info.type == GGML_TYPE_Q8_0) {
        dspark_embed_q8_0_kernel<<<(dim + 255) / 256, 256, 0, s>>>(
            (const block_q8_0 *)te->dev, anchor_tok, g_ds.d_xn, dim);
        CUDA_CHECK_LAST();
    } else {
        dequant_row_host((ggml_type_t)te->info.type, (const uint8_t *)te->data, anchor_tok, dim, g_ds.h_emb);
        CUDA_CHECK(cudaMemcpyAsync(g_ds.d_xn, g_ds.h_emb, (size_t)dim * sizeof(float), cudaMemcpyHostToDevice, s));
    }

    // Run 3-layer DSpark backbone + output_norm + LM head on slots 1..k
    if (g_ds.use_graphs) {
        if (!g_ds.graph_exec[k]) {
            cudaGraph_t graph = NULL;
            CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            ds_block_graph_body(k, s);
            CUDA_CHECK(cudaStreamEndCapture(s, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&g_ds.graph_exec[k], graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        CUDA_CHECK(cudaGraphLaunch(g_ds.graph_exec[k], s));
    } else {
        ds_block_graph_body(k, s);
    }

    // Markov RNN head: chain across draft positions 1..k
    const int rank = g_ds.rank;
    const int vocab_u = g_ds.vocab_draft;
    const int n_arg_blk = (vocab_u + 7) / 8;
    const float *d_frnn = g_ds.d_frnn_ring + (size_t)frnn_slot * dim;
    int32_t prev = anchor_tok;
    float cum_conf = 1.0f;
    int produced = 0;

    for (int i = 1; i <= k; ++i) {
        const int32_t safe_prev = (prev >= 0 && prev < vocab_u) ? prev : 0;
        const uint16_t *w1_row = g_ds.markov_w1_host + (size_t)safe_prev * rank;
        for (int r = 0; r < rank; ++r) {
            g_ds.h_w1_prev[r] = bf16_to_f32_host(w1_row[r]);
        }
        CUDA_CHECK(cudaMemcpyAsync(g_ds.d_w1_prev, g_ds.h_w1_prev,
                                   (size_t)rank * sizeof(float), cudaMemcpyHostToDevice, s));

        dspark_joint_proj_kernel<<<(3 * rank) / 4, dim3(32, 4), 0, s>>>(
            (const uint16_t *)g_ds.joint_proj_w,
            g_ds.joint_proj_b,
            g_ds.d_state,
            g_ds.d_w1_prev,
            g_ds.d_hidden + (size_t)i * dim,
            d_frnn,
            g_ds.d_joint,
            rank, dim, 3 * rank);
        CUDA_CHECK_LAST();

        dspark_gru_update_kernel<<<1, rank, 0, s>>>(g_ds.d_joint, g_ds.d_state, g_ds.d_markov, rank);
        CUDA_CHECK_LAST();

        const float *base_col = g_ds.d_base_logits + (size_t)(i - 1) * vocab_u;
        dspark_w2_softcap_argmax_p1_kernel<<<n_arg_blk, dim3(32, 8), 0, s>>>(
            (const uint16_t *)g_ds.markov_w2_w,
            g_ds.markov_w2_b,
            base_col,
            g_ds.d_markov,
            g_ds.d_block_max,
            g_ds.d_block_idx,
            g_ds.d_block_lse,
            vocab_u,
            g_ds.softcap);
        CUDA_CHECK_LAST();

        dspark_argmax_p2_kernel<<<1, 256, 0, s>>>(
            g_ds.d_block_max, g_ds.d_block_idx, g_ds.d_block_lse, g_ds.d_step_res, n_arg_blk);
        CUDA_CHECK_LAST();

        CUDA_CHECK(cudaMemcpyAsync(g_ds.h_step_res, g_ds.d_step_res, sizeof(dspark_step_res_t),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));

        prev = g_ds.h_step_res->tok;
        const float conf = g_ds.h_step_res->conf;
        out_tokens[i - 1] = prev;
        if (out_confs) out_confs[i - 1] = conf;
        produced = i;

        cum_conf *= conf;
        if (min_cum_conf_stop != NULL && i < k && cum_conf < *min_cum_conf_stop) {
            break;
        }
    }

    return produced;
}

extern "C" int inkling2_dspark_draft(int32_t anchor_tok, int pos, int k_req, int32_t *out_tokens) {
    return inkling2_dspark_draft_ex(anchor_tok, pos, k_req, out_tokens, NULL, NULL);
}
