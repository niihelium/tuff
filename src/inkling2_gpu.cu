#include "inkling2_gpu.h"
#include "cuda_check.h"
#include <cuda_fp16.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define INKLING2_GGML_TYPE_NVFP4 40
#define INKLING2_MAX_MIX_STATES  32
#define INKLING2_MAX_HITS        16

// -----------------------------------------------------------------------------
// NVFP4 block layout & constant-memory LUTs
// -----------------------------------------------------------------------------
typedef struct {
    uint8_t d[4];   // UE4M3 scales (1 per 16-element sub-block)
    uint8_t qs[32]; // packed 4-bit E2M1 nibbles (64 values)
} inkling2_block_nvfp4;
GGML_STATIC_ASSERT(sizeof(inkling2_block_nvfp4) == 36, "wrong nvfp4 block size");

__constant__ float c_ue4m3_lut[256];
__constant__ float c_fp4_lut[16];

static pthread_once_t g_lut_once = PTHREAD_ONCE_INIT;
static volatile int   g_luts_ready = 0;

static float ggml_ue4m3_to_fp32_host(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    int   exp = (x >> 3) & 0xF;
    int   man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = ldexpf((float)man, -9);
    } else {
        raw = ldexpf(1.0f + (float)man / 8.0f, exp - 7);
    }
    return raw * 0.5f;
}

static void init_luts_impl(void) {
    float h_ue4m3[256];
    for (int i = 0; i < 256; ++i) {
        h_ue4m3[i] = ggml_ue4m3_to_fp32_host((uint8_t)i);
    }
    static const float h_fp4[16] = {
        0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };
    CUDA_CHECK(cudaMemcpyToSymbol(c_ue4m3_lut, h_ue4m3, sizeof(h_ue4m3)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_fp4_lut,   h_fp4,   sizeof(h_fp4)));
    g_luts_ready = 1;
}

void inkling2_gpu_init_luts(void) {
    if (g_luts_ready) return;
    pthread_once(&g_lut_once, init_luts_impl);
}

static cudaStream_t g_stream = 0;

void inkling2_gpu_set_stream(cudaStream_t s) {
    g_stream = s;
    if (!g_luts_ready) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            inkling2_gpu_init_luts();
        }
    }
}

// -----------------------------------------------------------------------------
// Device helpers
// -----------------------------------------------------------------------------
static __device__ __forceinline__ float warp_reduce_sum_f(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, mask, 32);
    }
    return x;
}

static __device__ __forceinline__ float half_bits_to_f32(uint16_t bits) {
    __half h;
    *(uint16_t *)&h = bits;
    return __half2float(h);
}

static __device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float((uint32_t)bits << 16);
}

static __device__ __forceinline__ float situ_act(float g, float u, float beta, float lb) {
    float act = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    float up  = (lb > 0.0f) ? (lb * tanhf(u / lb)) : u;
    return act * up;
}

// -----------------------------------------------------------------------------
// Q8_1 block layout & __dp4a helpers (zero __constant__ memory indexing)
// -----------------------------------------------------------------------------
#define INKLING2_QK8_1          32
#define INKLING2_QI8_0          8
#define INKLING2_VDR_Q8_0_Q8_1  2
#define INKLING2_QI_NVFP4       8
#define INKLING2_VDR_NVFP4_Q8_1 4

typedef struct {
    __half2 ds;
    int8_t  qs[INKLING2_QK8_1];
} inkling2_block_q8_1;
GGML_STATIC_ASSERT(sizeof(inkling2_block_q8_1) == 36, "wrong q8_1 block size/padding");

static __device__ __forceinline__ int get_int_b2_c(const void *x, int i32) {
    const uint16_t *x16 = (const uint16_t *)x; // block_q8_0 is 34B -> 2-byte aligned
    return (int)((uint32_t)x16[2 * i32 + 0] | ((uint32_t)x16[2 * i32 + 1] << 16));
}

static __device__ __forceinline__ int get_int_b4_c(const void *x, int i32) {
    return ((const int *)x)[i32];
}

// Register-only UE4M3 -> FP32 (includes /2 factor matching doubled kvalues_fp4).
static __device__ __forceinline__ float ue4m3_to_fp32_dev(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xFU;
    const uint32_t man = x & 0x7U;
    if (exp == 0) {
        return (float)man * (1.0f / 1024.0f);
    }
    return __uint_as_float(((exp + 119U) << 23) | (man << 20));
}

// Select 8x4-bit FP4 values from doubled kvalues_fp4 using __byte_perm (zero constant-cache loads).
// kvalues_fp4 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
static __device__ __forceinline__ int2 get_int_from_table_16_fp4(int q4) {
    constexpr uint32_t t0 = 0x03020100u;
    constexpr uint32_t t1 = 0x0c080604u;
    constexpr uint32_t t2 = 0xfdfeff00u;
    constexpr uint32_t t3 = 0xf4f8fafcu;

    uint32_t tmp[2];
    const uint32_t low_high_sel = 0x32103210u | (((uint32_t)q4 & 0x88888888u) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16u * i;
        const uint32_t q_s   = (uint32_t)q4 >> shift;
        const uint32_t low   = __byte_perm(t0, t1, q_s);
        const uint32_t high  = __byte_perm(t2, t3, q_s);
        tmp[i] = __byte_perm(low, high, low_high_sel >> shift);
    }
    return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420u),
                     (int)__byte_perm(tmp[0], tmp[1], 0x7531u));
}

static __device__ __forceinline__ float vec_dot_q8_0_q8_1_c(
        const block_q8_0 * __restrict__ bq8_0,
        const inkling2_block_q8_1 * __restrict__ bq8_1,
        int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < INKLING2_VDR_Q8_0_Q8_1; ++i) {
        const int v = get_int_b2_c(bq8_0->qs, iqs + i);
        const int u = get_int_b4_c(bq8_1->qs, iqs + i);
        sumi = __dp4a(v, u, sumi);
    }
    return half_bits_to_f32(bq8_0->d) * __low2float(bq8_1->ds) * (float)sumi;
}

static __device__ __forceinline__ float vec_dot_nvfp4_q8_1_c(
        const inkling2_block_nvfp4 * __restrict__ bq4,
        const inkling2_block_q8_1 * __restrict__ bq8_1,
        int iqs) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < INKLING2_VDR_NVFP4_Q8_1 / 2; ++i) {
        const int iqs0 = iqs + 2 * i;
        const int iqs1 = iqs0 + 1;
        const int is   = iqs0 >> 1;
        const int2 v0  = get_int_from_table_16_fp4(get_int_b4_c(bq4->qs, iqs0));
        const int2 v1  = get_int_from_table_16_fp4(get_int_b4_c(bq4->qs, iqs1));
        const inkling2_block_q8_1 *bq8 = bq8_1 + (is >> 1);
        const int i8   = (is & 1) << 2;

        int sumi = __dp4a(v0.x, get_int_b4_c(bq8->qs, i8 + 0), 0);
        sumi     = __dp4a(v0.y, get_int_b4_c(bq8->qs, i8 + 2), sumi);
        sumi     = __dp4a(v1.x, get_int_b4_c(bq8->qs, i8 + 1), sumi);
        sumi     = __dp4a(v1.y, get_int_b4_c(bq8->qs, i8 + 3), sumi);

        const float d = ue4m3_to_fp32_dev(bq4->d[is]) * __low2float(bq8->ds);
        sum += d * (float)sumi;
    }
    return sum;
}

// -----------------------------------------------------------------------------
// Quantize FP32 -> Q8_1 (32 elements per warp)
// -----------------------------------------------------------------------------
__global__ void inkling2_quantize_q8_1_kernel(
        const float * __restrict__ x,
        inkling2_block_q8_1 * __restrict__ y,
        int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float xi = (i < n) ? x[i] : 0.0f;
    float amax = fabsf(xi);
    float sum  = xi;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask, 32));
        sum += __shfl_xor_sync(0xffffffff, sum, mask, 32);
    }
    const float d  = amax / 127.0f;
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const int8_t q = (int8_t)__float2int_rn(xi * id);
    if (i >= n) return;
    y[i / INKLING2_QK8_1].qs[i % INKLING2_QK8_1] = q;
    if ((i & (INKLING2_QK8_1 - 1)) == 0) {
        y[i / INKLING2_QK8_1].ds = make_half2(__float2half(d), __float2half(sum));
    }
}

void inkling2_quantize_q8_1(const float *d_x, void *d_xq8, int n) {
    if (n <= 0) return;
    if (n % INKLING2_QK8_1 != 0) {
        fprintf(stderr, "[INKLING2 GPU] quantize_q8_1: n=%d not divisible by 32\n", n);
        abort();
    }
    const int threads = 256;
    const int blocks  = (n + threads - 1) / threads;
    inkling2_quantize_q8_1_kernel<<<blocks, threads, 0, g_stream>>>(
        d_x, (inkling2_block_q8_1 *)d_xq8, n);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// Matvec kernels (warp-per-row, 4 warps/block)
// -----------------------------------------------------------------------------
template <int ROWS_PER_BLOCK>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_mat_vec_q8_0_kernel(
        const block_q8_0 * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        int nblk,
        int out_dim) {
    const int row  = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const block_q8_0 * __restrict__ rw = w + (size_t)row * nblk;

    float sum = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        const block_q8_0 *blk = rw + b;
        const float d = half_bits_to_f32(blk->d);
        const float xv = x[b * QK8_0 + lane];
        sum = fmaf(d * (float)blk->qs[lane], xv, sum);
    }
    sum = warp_reduce_sum_f(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

void inkling2_mat_vec_q8_0_f32(const void *d_w, const float *d_x, float *d_y, int in_dim, int out_dim) {
    if (in_dim % QK8_0 != 0) {
        fprintf(stderr, "[INKLING2 GPU] mat_vec_q8_0_f32: in_dim=%d not divisible by 32\n", in_dim);
        abort();
    }
    const int nblk = in_dim / QK8_0;
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
    inkling2_mat_vec_q8_0_kernel<RPB><<<grid, block, 0, g_stream>>>(
        (const block_q8_0 *)d_w, d_x, d_y, nblk, out_dim);
    CUDA_CHECK_LAST();
}

template <int ROWS_PER_BLOCK>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_mat_vec_q8_0_q8_1_kernel(
        const block_q8_0 * __restrict__ w,
        const inkling2_block_q8_1 * __restrict__ x,
        float * __restrict__ y,
        int nblk,
        int out_dim) {
    constexpr int vdr = INKLING2_VDR_Q8_0_Q8_1;
    constexpr int tpsb = INKLING2_QI8_0 / vdr;                 // 4 lanes per block_q8_0
    constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI8_0; // 8 blocks per warp iter

    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;

    const block_q8_0 * __restrict__ rw = w + (size_t)row * nblk;
    const int kqs = vdr * (lane % tpsb);

    float tmp = 0.0f;
    for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
        tmp += vec_dot_q8_0_q8_1_c(rw + kbx, x + kbx, kqs);
    }
    tmp = warp_reduce_sum_f(tmp);
    if (lane == 0) {
        y[row] = tmp;
    }
}

void inkling2_mat_vec_q8_0_q8_1(const void *d_w, const void *d_xq8, float *d_y, int in_dim, int out_dim) {
    if (in_dim % QK8_0 != 0) {
        fprintf(stderr, "[INKLING2 GPU] mat_vec_q8_0_q8_1: in_dim=%d not divisible by 32\n", in_dim);
        abort();
    }
    const int nblk = in_dim / QK8_0;
    if (out_dim >= 65536) {
        constexpr int RPB = 8;
        dim3 block(32, RPB, 1);
        dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
        inkling2_mat_vec_q8_0_q8_1_kernel<RPB><<<grid, block, 0, g_stream>>>(
            (const block_q8_0 *)d_w, (const inkling2_block_q8_1 *)d_xq8, d_y, nblk, out_dim);
    } else {
        constexpr int RPB = 4;
        dim3 block(32, RPB, 1);
        dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
        inkling2_mat_vec_q8_0_q8_1_kernel<RPB><<<grid, block, 0, g_stream>>>(
            (const block_q8_0 *)d_w, (const inkling2_block_q8_1 *)d_xq8, d_y, nblk, out_dim);
    }
    CUDA_CHECK_LAST();
}

template <int ROWS_PER_BLOCK>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_mat_vec_bf16_kernel(
        const uint16_t * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        int in_dim,
        int out_dim) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const uint16_t * __restrict__ rw = w + (size_t)row * in_dim;

    float sum = 0.0f;
    for (int i = lane; i < in_dim; i += 32) {
        sum = fmaf(bf16_bits_to_f32(rw[i]), x[i], sum);
    }
    sum = warp_reduce_sum_f(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

void inkling2_mat_vec_bf16_f32(const void *d_w, const float *d_x, float *d_y, int in_dim, int out_dim) {
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
    inkling2_mat_vec_bf16_kernel<RPB><<<grid, block, 0, g_stream>>>(
        (const uint16_t *)d_w, d_x, d_y, in_dim, out_dim);
    CUDA_CHECK_LAST();
}

template <int ROWS_PER_BLOCK>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_mat_vec_f32_kernel(
        const float * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        int in_dim,
        int out_dim) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const float * __restrict__ rw = w + (size_t)row * in_dim;

    float sum = 0.0f;
    for (int i = lane; i < in_dim; i += 32) {
        sum = fmaf(rw[i], x[i], sum);
    }
    sum = warp_reduce_sum_f(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

void inkling2_mat_vec_f32_f32(const float *d_w, const float *d_x, float *d_y, int in_dim, int out_dim) {
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
    inkling2_mat_vec_f32_kernel<RPB><<<grid, block, 0, g_stream>>>(d_w, d_x, d_y, in_dim, out_dim);
    CUDA_CHECK_LAST();
}

static __device__ __forceinline__ float nvfp4_row_dot_warp(
        const inkling2_block_nvfp4 * __restrict__ rw,
        const float * __restrict__ x,
        int nblk,
        int lane) {
    const int s = lane >> 3; // 0..3 sub-block
    const int j = lane & 7;  // 0..7 element pair within sub-block
    const int x_off0 = s * 16 + j;
    const int x_off1 = x_off0 + 8;

    float sum = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        const inkling2_block_nvfp4 *blk = rw + b;
        const uint8_t q = blk->qs[lane];
        const float d   = c_ue4m3_lut[blk->d[s]];
        const float v0  = c_fp4_lut[q & 0x0F];
        const float v1  = c_fp4_lut[q >> 4];
        const float *xb = x + b * 64;
        sum = fmaf(d, fmaf(v0, xb[x_off0], v1 * xb[x_off1]), sum);
    }
    return warp_reduce_sum_f(sum);
}

template <int ROWS_PER_BLOCK>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_mat_vec_nvfp4_kernel(
        const inkling2_block_nvfp4 * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        int nblk,
        int out_dim,
        float scale) {
    const int row  = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const inkling2_block_nvfp4 * __restrict__ rw = w + (size_t)row * nblk;
    float sum = nvfp4_row_dot_warp(rw, x, nblk, lane);
    if (lane == 0) {
        y[row] = sum * scale;
    }
}

void inkling2_mat_vec_nvfp4_f32(const void *d_w, const float *d_x, float *d_y, int in_dim, int out_dim, float scale) {
    inkling2_gpu_init_luts();
    if (in_dim % 64 != 0) {
        fprintf(stderr, "[INKLING2 GPU] mat_vec_nvfp4_f32: in_dim=%d not divisible by 64\n", in_dim);
        abort();
    }
    const int nblk = in_dim / 64;
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
    inkling2_mat_vec_nvfp4_kernel<RPB><<<grid, block, 0, g_stream>>>(
        (const inkling2_block_nvfp4 *)d_w, d_x, d_y, nblk, out_dim, scale);
    CUDA_CHECK_LAST();
}

static __device__ __forceinline__ float nvfp4_row_dot_q8_1_warp(
        const inkling2_block_nvfp4 * __restrict__ rw,
        const inkling2_block_q8_1 * __restrict__ xq8,
        int nblk,
        int lane) {
    constexpr int vdr = INKLING2_VDR_NVFP4_Q8_1;
    constexpr int tpsb = INKLING2_QI_NVFP4 / vdr;                 // 2 lanes per block_nvfp4
    constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI_NVFP4; // 16 blocks per warp iter
    const int kqs = vdr * (lane % tpsb);

    float sum = 0.0f;
    for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
        sum += vec_dot_nvfp4_q8_1_c(rw + kbx, xq8 + kbx * 2, kqs);
    }
    return warp_reduce_sum_f(sum);
}

template <int ROWS_PER_BLOCK>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_mat_vec_nvfp4_q8_1_kernel(
        const inkling2_block_nvfp4 * __restrict__ w,
        const inkling2_block_q8_1 * __restrict__ xq8,
        float * __restrict__ y,
        int nblk,
        int out_dim,
        float scale) {
    const int row  = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const inkling2_block_nvfp4 * __restrict__ rw = w + (size_t)row * nblk;
    float sum = nvfp4_row_dot_q8_1_warp(rw, xq8, nblk, lane);
    if (lane == 0) {
        y[row] = sum * scale;
    }
}

void inkling2_mat_vec_nvfp4_q8_1(const void *d_w, const void *d_xq8, float *d_y, int in_dim, int out_dim, float scale) {
    if (in_dim % 64 != 0) {
        fprintf(stderr, "[INKLING2 GPU] mat_vec_nvfp4_q8_1: in_dim=%d not divisible by 64\n", in_dim);
        abort();
    }
    const int nblk = in_dim / 64;
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
    inkling2_mat_vec_nvfp4_q8_1_kernel<RPB><<<grid, block, 0, g_stream>>>(
        (const inkling2_block_nvfp4 *)d_w, (const inkling2_block_q8_1 *)d_xq8, d_y, nblk, out_dim, scale);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// Token embedding lookup (Q8_0)
// -----------------------------------------------------------------------------
__global__ void inkling2_embed_q8_0_kernel(
        const block_q8_0 * __restrict__ tok_embd,
        int token,
        float * __restrict__ out,
        int nblk) {
    const int b    = blockIdx.x;
    const int lane = threadIdx.x;
    const block_q8_0 *blk = tok_embd + (size_t)token * nblk + b;
    const float d = half_bits_to_f32(blk->d);
    out[b * QK8_0 + lane] = d * (float)blk->qs[lane];
}

void inkling2_embed_q8_0_f32(const void *d_tok_embd, int token, float *d_out, int n_embd) {
    if (n_embd % QK8_0 != 0) {
        fprintf(stderr, "[INKLING2 GPU] embed_q8_0_f32: n_embd=%d not divisible by 32\n", n_embd);
        abort();
    }
    const int nblk = n_embd / QK8_0;
    inkling2_embed_q8_0_kernel<<<nblk, QK8_0, 0, g_stream>>>((const block_q8_0 *)d_tok_embd, token, d_out, nblk);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// Batched RMSNorm (optional weight)
// -----------------------------------------------------------------------------
static __device__ __forceinline__ void inkling2_rmsnorm_block_impl(
        const float * __restrict__ xv,
        const float * __restrict__ w,
        float * __restrict__ ov,
        int dim,
        float eps) {
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int nwarps = blockDim.x >> 5;

    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float val = xv[i];
        sq = fmaf(val, val, sq);
    }
    sq = warp_reduce_sum_f(sq);

    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();

    __shared__ float s_inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < nwarps; ++k) tot += s_warp[k];
        s_inv_rms = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    if (w) {
        for (int i = tid; i < dim; i += blockDim.x) {
            ov[i] = xv[i] * inv_rms * w[i];
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            ov[i] = xv[i] * inv_rms;
        }
    }
}

__global__ void inkling2_rmsnorm_kernel(
        const float * __restrict__ x,
        const float * __restrict__ w,
        float * __restrict__ out,
        int dim,
        float eps) {
    const int v = blockIdx.x;
    inkling2_rmsnorm_block_impl(x + (size_t)v * dim, w, out + (size_t)v * dim, dim, eps);
}

void inkling2_rmsnorm_f32(const float *d_x, const float *d_w, float *d_out, int dim, int n_vecs, float eps) {
    if (n_vecs <= 0) return;
    int threads = (dim <= 128) ? 128 : 256;
    inkling2_rmsnorm_kernel<<<n_vecs, threads, 0, g_stream>>>(d_x, d_w, d_out, dim, eps);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// L2 head clip (optional scale + extra_scale or device tau)
// -----------------------------------------------------------------------------
__global__ void inkling2_l2_clip_heads_kernel(
        const float * __restrict__ x,
        const float * __restrict__ scale,
        float * __restrict__ out,
        int head_dim,
        float threshold,
        float extra_scale,
        const float * __restrict__ d_tau,
        int use_tau) {
    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    const size_t off = (size_t)h * head_dim;
    const float *xh = x + off;
    const float *sh = scale ? (scale + off) : nullptr;
    float       *oh = out + off;

    float sq = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = xh[i];
        if (sh) v *= sh[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum_f(sq);

    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();

    __shared__ float s_factor;
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < nwarps; ++k) tot += s_warp[k];
        const float mult = (use_tau != 0 && d_tau != nullptr) ? (*d_tau) : extra_scale;
        // x * (threshold / max(||x||_2, threshold)) * mult
        s_factor = (threshold * mult) * rsqrtf(fmaxf(tot, threshold * threshold));
    }
    __syncthreads();

    const float fac = s_factor;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = xh[i];
        if (sh) v *= sh[i];
        oh[i] = v * fac;
    }
}

static void inkling2_l2_clip_heads_launch(
        const float *d_x,
        const float *d_scale,
        float       *d_out,
        int          head_dim,
        int          n_heads,
        float        threshold,
        float        extra_scale,
        const float *d_tau,
        int          use_tau) {
    if (n_heads <= 0) return;
    int threads = (head_dim <= 32) ? 32 : ((head_dim <= 128) ? 128 : 256);
    inkling2_l2_clip_heads_kernel<<<n_heads, threads, 0, g_stream>>>(
        d_x, d_scale, d_out, head_dim, threshold, extra_scale, d_tau, use_tau);
    CUDA_CHECK_LAST();
}

void inkling2_l2_clip_heads_f32(
        const float *d_x,
        const float *d_scale,
        float       *d_out,
        int          head_dim,
        int          n_heads,
        float        threshold,
        float        extra_scale) {
    inkling2_l2_clip_heads_launch(
        d_x, d_scale, d_out, head_dim, n_heads, threshold, extra_scale, nullptr, 0);
}

void inkling2_l2_clip_heads_f32_dev(
        const float *d_x,
        const float *d_scale,
        float       *d_y,
        int          head_dim,
        int          n_heads,
        float        threshold,
        const float *d_tau,
        int          use_tau) {
    inkling2_l2_clip_heads_launch(
        d_x, d_scale, d_y, head_dim, n_heads, threshold, 1.0f, d_tau, use_tau);
}

// -----------------------------------------------------------------------------
// Depth attention residual: mix_blocks_f32
// -----------------------------------------------------------------------------
struct inkling2_ptr_list_t {
    const float *ptrs[INKLING2_MAX_MIX_STATES];
    int          count;
};

__global__ void inkling2_mix_score_kernel(
        inkling2_ptr_list_t states,
        const float * __restrict__ query,
        float * __restrict__ inv_rms_out,
        float * __restrict__ scores_out,
        int n_embd,
        int n_queries,
        float eps) {
    const int s    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    const float *xs = states.ptrs[s];
    float sq = 0.0f;
    float qdot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float xv = xs[i];
        sq = fmaf(xv, xv, sq);
        for (int q = 0; q < n_queries; ++q) {
            qdot[q] = fmaf(xv, query[(size_t)q * n_embd + i], qdot[q]);
        }
    }

    sq = warp_reduce_sum_f(sq);
    for (int q = 0; q < n_queries; ++q) {
        qdot[q] = warp_reduce_sum_f(qdot[q]);
    }

    __shared__ float s_sq[8];
    __shared__ float s_qd[4][8];
    if (lane == 0) {
        s_sq[warp] = sq;
        for (int q = 0; q < n_queries; ++q) {
            s_qd[q][warp] = qdot[q];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float tot_sq = 0.0f;
        for (int k = 0; k < nwarps; ++k) tot_sq += s_sq[k];
        const float inv_rms = rsqrtf(tot_sq / (float)n_embd + eps);
        const float scale   = inv_rms * rsqrtf((float)n_embd);
        inv_rms_out[s] = inv_rms;
        for (int q = 0; q < n_queries; ++q) {
            float tot_dot = 0.0f;
            for (int k = 0; k < nwarps; ++k) tot_dot += s_qd[q][k];
            scores_out[q * states.count + s] = tot_dot * scale;
        }
    }
}

__global__ void inkling2_mix_combine_kernel(
        inkling2_ptr_list_t states,
        const float * __restrict__ inv_rms,
        const float * __restrict__ scores,
        float * __restrict__ out,
        int n_embd) {
    const int q   = blockIdx.x;
    const int tid = threadIdx.x;
    const int N   = states.count;

    __shared__ float s_w[INKLING2_MAX_MIX_STATES];
    if (tid == 0) {
        const float *sc = scores + q * N;
        float m = sc[0];
        for (int s = 1; s < N; ++s) {
            if (sc[s] > m) m = sc[s];
        }
        float sum = 0.0f;
        for (int s = 0; s < N; ++s) {
            float e = expf(sc[s] - m);
            s_w[s] = e;
            sum += e;
        }
        const float inv_sum = 1.0f / sum;
        for (int s = 0; s < N; ++s) {
            s_w[s] = s_w[s] * inv_sum * inv_rms[s];
        }
    }
    __syncthreads();

    float *oq = out + (size_t)q * n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < N; ++s) {
            acc = fmaf(s_w[s], states.ptrs[s][i], acc);
        }
        oq[i] = acc;
    }
}

void inkling2_mix_blocks_f32(
        const float *const *h_states,
        int                 n_states,
        const float        *d_query,
        float              *d_out,
        float              *d_scratch,
        int                 n_embd,
        int                 n_queries,
        float               eps) {
    if (n_states <= 0 || n_states > INKLING2_MAX_MIX_STATES || n_queries <= 0 || n_queries > 4) {
        fprintf(stderr, "[INKLING2 GPU] mix_blocks_f32: invalid n_states=%d n_queries=%d\n", n_states, n_queries);
        abort();
    }
    inkling2_ptr_list_t list;
    list.count = n_states;
    for (int s = 0; s < n_states; ++s) {
        list.ptrs[s] = h_states[s];
    }
    float *d_inv_rms = d_scratch;
    float *d_scores  = d_scratch + n_states;
    inkling2_mix_score_kernel<<<n_states, 256, 0, g_stream>>>(
        list, d_query, d_inv_rms, d_scores, n_embd, n_queries, eps);
    CUDA_CHECK_LAST();
    inkling2_mix_combine_kernel<<<n_queries, 256, 0, g_stream>>>(
        list, d_inv_rms, d_scores, d_out, n_embd);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// Loop control: gated cross-pass message merge
// -----------------------------------------------------------------------------
template <int ROWS_PER_BLOCK>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_loop_control_epilogue_kernel(
        const float * __restrict__ cur,
        const float * __restrict__ msg,
        const float * __restrict__ h,
        const float * __restrict__ ctrl_gain,
        const float * __restrict__ ctrl_forget,
        float * __restrict__ out,
        int n_embd,
        int gate_rank) {
    const int row  = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= n_embd) return;
    const int lane = threadIdx.x;

    const float *wg = ctrl_gain   + (size_t)row * gate_rank;
    const float *wf = ctrl_forget + (size_t)row * gate_rank;

    float dg = 0.0f;
    float df = 0.0f;
    for (int i = lane; i < gate_rank; i += 32) {
        const float hi = h[i];
        dg = fmaf(wg[i], hi, dg);
        df = fmaf(wf[i], hi, df);
    }
    dg = warp_reduce_sum_f(dg);
    df = warp_reduce_sum_f(df);

    if (lane == 0) {
        const float gain   = tanhf(dg);
        const float forget = tanhf(df);
        const float c = cur[row];
        const float m = msg[row];
        out[row] = (c - forget * c) + gain * m;
    }
}

__global__ void inkling2_loop_dual_rmsnorm_kernel(
        const float * __restrict__ cur,
        const float * __restrict__ msg,
        float * __restrict__ gate,
        int n_embd,
        float eps) {
    const float *xv = (blockIdx.x == 0) ? cur : msg;
    float       *ov = gate + (size_t)blockIdx.x * n_embd;
    inkling2_rmsnorm_block_impl(xv, nullptr, ov, n_embd, eps);
}

void inkling2_loop_control_f32(
        const float *d_cur,
        const float *d_msg,
        const float *d_ctrl_down,
        const float *d_ctrl_gain,
        const float *d_ctrl_forget,
        float       *d_out,
        float       *d_scratch,
        int          n_embd,
        int          gate_rank,
        float        eps) {
    float *d_gate = d_scratch;              // [2 * n_embd]
    float *d_h    = d_scratch + 2 * n_embd; // [gate_rank]

    inkling2_loop_dual_rmsnorm_kernel<<<2, 256, 0, g_stream>>>(d_cur, d_msg, d_gate, n_embd, eps);
    CUDA_CHECK_LAST();
    inkling2_mat_vec_f32_f32(d_ctrl_down, d_gate, d_h, 2 * n_embd, gate_rank);

    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((n_embd + RPB - 1) / RPB), 1, 1);
    inkling2_loop_control_epilogue_kernel<RPB><<<grid, block, 0, g_stream>>>(
        d_cur, d_msg, d_h, d_ctrl_gain, d_ctrl_forget, d_out, n_embd, gate_rank);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// ShortConv1D step (n_conv = 4, optional dynamic per-head taps)
// -----------------------------------------------------------------------------
__global__ void inkling2_shortconv_step_kernel(
        const float * __restrict__ cur,
        const float * __restrict__ weight,
        const float * __restrict__ dynamic,
        float * __restrict__ state,
        float * __restrict__ out,
        int n_channels,
        int n_conv,
        int head_dim,
        float scale) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_channels) return;

    const int n_past = n_conv - 1;
    float *sc = state + (size_t)c * n_past;
    const float *wc = weight + (size_t)c * n_conv;

    // Load history [t-(n_conv-1) .. t-1] + cur[t]
    float x0 = sc[0];
    float x1 = (n_past > 1) ? sc[1] : 0.0f;
    float x2 = (n_past > 2) ? sc[2] : 0.0f;
    float xt = cur[c];

    // Shift state -> [t-2, t-1, t]
    if (n_past == 3) {
        sc[0] = x1;
        sc[1] = x2;
        sc[2] = xt;
    } else {
        for (int j = 0; j < n_past - 1; ++j) sc[j] = sc[j + 1];
        sc[n_past - 1] = xt;
    }

    float conv_sum;
    if (n_conv == 4) {
        conv_sum = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + xt * wc[3];
        if (dynamic) {
            const int h = c / head_dim;
            const float *dyn = dynamic + (size_t)h * 4;
            // lag=0 -> cur[t], lag=1 -> t-1, lag=2 -> t-2, lag=3 -> t-3
            conv_sum += xt * dyn[0] + x2 * dyn[1] + x1 * dyn[2] + x0 * dyn[3];
        }
    } else {
        // Generic fallback for non-4 n_conv
        conv_sum = xt * wc[n_conv - 1];
        for (int j = 0; j < n_past; ++j) {
            float xj = (j == 0) ? x0 : ((j == 1) ? x1 : x2);
            conv_sum += xj * wc[j];
        }
        if (dynamic) {
            const int h = c / head_dim;
            const float *dyn = dynamic + (size_t)h * n_conv;
            conv_sum += xt * dyn[0];
            for (int lag = 1; lag < n_conv; ++lag) {
                int xidx = n_past - lag;
                float xj = (xidx == 0) ? x0 : ((xidx == 1) ? x1 : x2);
                conv_sum += xj * dyn[lag];
            }
        }
    }

    out[c] = (xt + conv_sum) * scale;
}

void inkling2_shortconv_step_f32(
        const float *d_cur,
        const float *d_weight,
        const float *d_dynamic,
        float       *d_state,
        float       *d_out,
        int          n_channels,
        int          n_conv,
        int          n_heads) {
    const int head_dim = (d_dynamic && n_heads > 0) ? (n_channels / n_heads) : n_channels;
    const float scale = 1.0f / sqrtf((float)((d_dynamic ? 2 : 1) * n_conv + 1));
    const int threads = 256;
    const int blocks  = (n_channels + threads - 1) / threads;
    inkling2_shortconv_step_kernel<<<blocks, threads, 0, g_stream>>>(
        d_cur, d_weight, d_dynamic, d_state, d_out, n_channels, n_conv, head_dim, scale);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// Attention: F16 KV write + Flash-Decoding with relative bias, sink, and sigmoid gate
// -----------------------------------------------------------------------------
__global__ void inkling2_kv_write_f16_kernel(
        const float * __restrict__ k,
        const float * __restrict__ v,
        __half * __restrict__ k_cache,
        __half * __restrict__ v_cache,
        int n_head_kv,
        int head_dim,
        int kv_cap,
        int is_swa,
        int pos_val,
        const int * __restrict__ d_pos) {
    const int kv_h = blockIdx.x;
    const int d    = threadIdx.x;
    if (kv_h >= n_head_kv || d >= head_dim) return;

    const int pos       = d_pos ? *d_pos : pos_val;
    const int write_idx = is_swa ? (pos % kv_cap) : pos;

    const size_t src_idx = (size_t)kv_h * head_dim + d;
    const size_t dst_idx = ((size_t)kv_h * kv_cap + (size_t)write_idx) * head_dim + d;
    k_cache[dst_idx] = __float2half(k[src_idx]);
    v_cache[dst_idx] = __float2half(v[src_idx]);
}

__global__ void inkling2_attn_decode_f16_kernel(
        const float * __restrict__ q,
        const float * __restrict__ r,
        const float * __restrict__ rel_bias,
        const float * __restrict__ sinks,
        const float * __restrict__ gate,
        const __half * __restrict__ k_cache,
        const __half * __restrict__ v_cache,
        float * __restrict__ out,
        int n_head,
        int n_head_kv,
        int n_rel,
        int n_extent,
        int kv_cap,
        int is_swa,
        int pos_val,
        const int * __restrict__ d_pos) {
    constexpr int HD = 128;
    constexpr int NW = 8;
    const int h    = blockIdx.x;
    if (h >= n_head) return;

    const int pos        = d_pos ? *d_pos : pos_val;
    const int kv_len     = is_swa ? min(pos + 1, kv_cap) : (pos + 1);
    const int ring_start = (is_swa && pos >= kv_cap) ? (pos - kv_cap + 1) : 0;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    const int kv_h = h / (n_head / n_head_kv);
    const float inv_sqrt_d = 1.0f / sqrtf((float)HD);
    const float sink_h = sinks[h];

    __shared__ float s_R[32];
    if (tid < n_rel) {
        s_R[tid] = r[(size_t)h * n_rel + tid];
    }
    __syncthreads();

    const float *qh = q + (size_t)h * HD;
    const float q0 = qh[lane +  0];
    const float q1 = qh[lane + 32];
    const float q2 = qh[lane + 64];
    const float q3 = qh[lane + 96];

    const __half *k_base = k_cache + (size_t)kv_h * kv_cap * HD;
    const __half *v_base = v_cache + (size_t)kv_h * kv_cap * HD;

    // Virtual 0 sink lives in warp 0's initial state (m=0, l=1, o=0).
    float m_w = (warp == 0) ? 0.0f : -INFINITY;
    float l_w = (warp == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const float r_lane = (lane < n_rel) ? s_R[lane] : 0.0f;

    for (int step = warp; step < kv_len; step += NW) {
        const int kv_pos   = ring_start + step;
        const int read_idx = is_swa ? (kv_pos % kv_cap) : kv_pos;
        const size_t off = (size_t)read_idx * HD + lane;

        const float k0 = __half2float(k_base[off +  0]);
        const float k1 = __half2float(k_base[off + 32]);
        const float k2 = __half2float(k_base[off + 64]);
        const float k3 = __half2float(k_base[off + 96]);

        float kq_dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        kq_dot = warp_reduce_sum_f(kq_dot);

        const int dist = pos - kv_pos;
        float rb = 0.0f;
        if (dist < n_extent && lane < n_rel) {
            rb = rel_bias[(size_t)dist * n_rel + lane] * r_lane;
        }
        rb = warp_reduce_sum_f(rb);

        const float score = kq_dot * inv_sqrt_d + rb - sink_h;
        const float m_next = fmaxf(m_w, score);
        const float alpha  = (l_w > 0.0f) ? expf(m_w - m_next) : 0.0f;
        const float beta   = expf(score - m_next);

        l_w = l_w * alpha + beta;
        o0  = o0 * alpha + beta * __half2float(v_base[off +  0]);
        o1  = o1 * alpha + beta * __half2float(v_base[off + 32]);
        o2  = o2 * alpha + beta * __half2float(v_base[off + 64]);
        o3  = o3 * alpha + beta * __half2float(v_base[off + 96]);
        m_w = m_next;
    }

    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_o[NW][HD];

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_o[warp][lane +  0] = o0;
    s_o[warp][lane + 32] = o1;
    s_o[warp][lane + 64] = o2;
    s_o[warp][lane + 96] = o3;
    __syncthreads();

    if (tid < HD) {
        float m_glob = s_m[0];
        for (int w = 1; w < NW; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_glob) {
                m_glob = s_m[w];
            }
        }
        float l_glob = 0.0f;
        float o_glob = 0.0f;
        for (int w = 0; w < NW; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = expf(s_m[w] - m_glob);
                l_glob += s_l[w] * sc;
                o_glob += s_o[w][tid] * sc;
            }
        }
        const float out_val = o_glob / l_glob;
        const float g_val   = 1.0f / (1.0f + expf(-gate[(size_t)h * HD + tid]));
        out[(size_t)h * HD + tid] = out_val * g_val;
    }
}

static void inkling2_attn_launch(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        void        *d_k_cache_slot,
        void        *d_v_cache_slot,
        float       *d_out,
        int          n_head,
        int          n_head_kv,
        int          head_dim,
        int          n_rel,
        int          n_extent,
        int          kv_cap,
        int          is_swa,
        int          pos_val,
        const int   *d_pos) {
    if (head_dim != 128 || n_rel > 32) {
        fprintf(stderr, "[INKLING2 GPU] %s: unsupported head_dim=%d or n_rel=%d\n",
                d_pos ? "attn_f32_dev" : "attn_f32", head_dim, n_rel);
        abort();
    }
    inkling2_kv_write_f16_kernel<<<n_head_kv, head_dim, 0, g_stream>>>(
        d_k, d_v, (__half *)d_k_cache_slot, (__half *)d_v_cache_slot,
        n_head_kv, head_dim, kv_cap, is_swa, pos_val, d_pos);
    CUDA_CHECK_LAST();

    inkling2_attn_decode_f16_kernel<<<n_head, 256, 0, g_stream>>>(
        d_q, d_r, d_rel_bias, d_sinks, d_gate,
        (const __half *)d_k_cache_slot, (const __half *)d_v_cache_slot,
        d_out, n_head, n_head_kv, n_rel, n_extent, kv_cap, is_swa, pos_val, d_pos);
    CUDA_CHECK_LAST();
}

void inkling2_attn_f32(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        void        *d_k_cache_slot,
        void        *d_v_cache_slot,
        float       *d_out,
        int          n_head,
        int          n_head_kv,
        int          head_dim,
        int          n_rel,
        int          n_extent,
        int          kv_cap,
        int          is_swa,
        int          pos) {
    inkling2_attn_launch(
        d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
        d_k_cache_slot, d_v_cache_slot, d_out,
        n_head, n_head_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, pos, nullptr);
}

void inkling2_attn_f32_dev(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        void        *d_k_cache,
        void        *d_v_cache,
        float       *d_out,
        int          n_head,
        int          n_kv,
        int          head_dim,
        int          n_rel,
        int          n_extent,
        int          kv_cap,
        int          is_swa,
        const int   *d_pos) {
    inkling2_attn_launch(
        d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
        d_k_cache, d_v_cache, d_out,
        n_head, n_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, 0, d_pos);
}

// -----------------------------------------------------------------------------
// MoE Router: sigmoid gating, optional bias for selection, top-k, norm + scale
// -----------------------------------------------------------------------------
template <int NE, int TOPK>
__global__ void inkling2_router_topk_kernel(
        const float * __restrict__ x,
        const float * __restrict__ gate_inp,
        const float * __restrict__ bias,
        int * __restrict__ ids_out,
        float * __restrict__ w_out,
        int n_embd,
        float expert_weights_scale) {
    constexpr int NC = NE / 32;
    __shared__ float s_logit[NE];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int e = warp + 32 * c;
        const float *wrow = gate_inp + (size_t)e * n_embd;
        float acc = 0.0f;
        for (int i = lane; i < n_embd; i += 32) {
            acc = fmaf(wrow[i], x[i], acc);
        }
        acc = warp_reduce_sum_f(acc);
        if (lane == 0) s_logit[e] = acc;
    }
    __syncthreads();

    if (warp != 0) return;

    float p[NC], sel[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int e = lane + 32 * c;
        const float logit = s_logit[e];
        p[c]   = 1.0f / (1.0f + expf(-logit));
        sel[c] = p[c] + (bias ? bias[e] : 0.0f);
    }

    int   my_id = -1;
    float my_p  = 0.0f;
    float psum  = 0.0f;

#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float bv = sel[0];
        int   bi = lane;
#pragma unroll
        for (int c = 1; c < NC; ++c) {
            if (sel[c] > bv) {
                bv = sel[c];
                bi = lane + 32 * c;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, mask, 32);
            int   oi = __shfl_xor_sync(0xffffffff, bi, mask, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float wp = __shfl_sync(0xffffffff, p[0], bi & 31, 32);
#pragma unroll
        for (int c = 1; c < NC; ++c) {
            const float wc = __shfl_sync(0xffffffff, p[c], bi & 31, 32);
            if ((bi >> 5) == c) wp = wc;
        }
        if (lane == k) {
            my_id = bi;
            my_p  = wp;
        }
        psum += wp;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (bi == lane + 32 * c) sel[c] = -INFINITY;
        }
    }

    const float inv_denom = expert_weights_scale / (psum + 1e-20f);
    if (lane < TOPK) {
        ids_out[lane] = my_id;
        w_out[lane]   = my_p * inv_denom;
    }
}

void inkling2_router_top8_f32(
        const float *d_cur,
        const float *d_gate_inp,
        const float *d_exp_probs_b,
        int         *d_ids_out,
        float       *d_w_out,
        int          n_embd,
        int          n_expert,
        int          top_k,
        float        expert_weights_scale) {
    if (n_expert == 128 && top_k == 8) {
        inkling2_router_topk_kernel<128, 8><<<1, 1024, 0, g_stream>>>(
            d_cur, d_gate_inp, d_exp_probs_b, d_ids_out, d_w_out, n_embd, expert_weights_scale);
    } else if (n_expert == 64 && top_k == 8) {
        inkling2_router_topk_kernel<64, 8><<<1, 1024, 0, g_stream>>>(
            d_cur, d_gate_inp, d_exp_probs_b, d_ids_out, d_w_out, n_embd, expert_weights_scale);
    } else {
        fprintf(stderr, "[INKLING2 GPU] router_top8: unsupported n_expert=%d top_k=%d\n", n_expert, top_k);
        abort();
    }
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// Hit Experts Eval (NVFP4 & Q8_0): fused gate_up + SiTU, then weighted down sum
// -----------------------------------------------------------------------------
struct inkling2_hit_args_t {
    const void *d_gu[INKLING2_MAX_HITS];
    const void *d_down[INKLING2_MAX_HITS];
    float       scale_gu[INKLING2_MAX_HITS];
    float       scale_down_w[INKLING2_MAX_HITS];
    int         n_hits;
};

template <int ROWS_PER_BLOCK, bool IS_NVFP4>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_hit_gate_up_situ_kernel(
        inkling2_hit_args_t args,
        const float * __restrict__ x,
        float * __restrict__ act_out,
        int n_embd,
        int ffn_dim,
        float situ_beta,
        float situ_linear_beta) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= ffn_dim) return;
    const int k    = blockIdx.y;
    const int lane = threadIdx.x;
    const float sc = args.scale_gu[k];

    float g_dot, u_dot;
    if (IS_NVFP4) {
        const int nblk = n_embd / 64;
        const inkling2_block_nvfp4 *base = (const inkling2_block_nvfp4 *)args.d_gu[k];
        g_dot = nvfp4_row_dot_warp(base + (size_t)row * nblk, x, nblk, lane);
        u_dot = nvfp4_row_dot_warp(base + (size_t)(ffn_dim + row) * nblk, x, nblk, lane);
    } else {
        const int nblk = n_embd / QK8_0;
        const block_q8_0 *base = (const block_q8_0 *)args.d_gu[k];
        const block_q8_0 *rg = base + (size_t)row * nblk;
        const block_q8_0 *ru = base + (size_t)(ffn_dim + row) * nblk;
        float sg = 0.0f, su = 0.0f;
        for (int b = 0; b < nblk; ++b) {
            const float xv = x[b * QK8_0 + lane];
            const float dg = half_bits_to_f32(rg[b].d);
            const float du = half_bits_to_f32(ru[b].d);
            sg = fmaf(dg * (float)rg[b].qs[lane], xv, sg);
            su = fmaf(du * (float)ru[b].qs[lane], xv, su);
        }
        g_dot = warp_reduce_sum_f(sg);
        u_dot = warp_reduce_sum_f(su);
    }

    if (lane == 0) {
        act_out[(size_t)k * ffn_dim + row] = situ_act(g_dot * sc, u_dot * sc, situ_beta, situ_linear_beta);
    }
}

template <int ROWS_PER_BLOCK, bool IS_NVFP4>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_hit_down_sum_kernel(
        inkling2_hit_args_t args,
        const float * __restrict__ act_in,
        float * __restrict__ out,
        int ffn_dim,
        int n_embd) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= n_embd) return;
    const int lane = threadIdx.x;

    float total = 0.0f;
    for (int k = 0; k < args.n_hits; ++k) {
        const float *ak = act_in + (size_t)k * ffn_dim;
        float dot;
        if (IS_NVFP4) {
            const int nblk = ffn_dim / 64;
            const inkling2_block_nvfp4 *rw = (const inkling2_block_nvfp4 *)args.d_down[k] + (size_t)row * nblk;
            dot = nvfp4_row_dot_warp(rw, ak, nblk, lane);
        } else {
            const int nblk = ffn_dim / QK8_0;
            const block_q8_0 *rw = (const block_q8_0 *)args.d_down[k] + (size_t)row * nblk;
            float s = 0.0f;
            for (int b = 0; b < nblk; ++b) {
                const float d = half_bits_to_f32(rw[b].d);
                s = fmaf(d * (float)rw[b].qs[lane], ak[b * QK8_0 + lane], s);
            }
            dot = warp_reduce_sum_f(s);
        }
        if (lane == 0) {
            total += dot * args.scale_down_w[k];
        }
    }

    if (lane == 0) {
        out[row] = total;
    }
}

void inkling2_hit_experts_eval(
        int                exps_type,
        const float       *d_x,
        int                n_hits,
        const void *const *h_d_gu,
        const void *const *h_d_down,
        const float       *h_scale_gu,
        const float       *h_scale_down,
        const float       *h_w,
        float             *d_act_scratch,
        float             *d_out,
        int                n_embd,
        int                ffn_dim,
        float              situ_beta,
        float              situ_linear_beta) {
    if (n_hits <= 0) {
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, (size_t)n_embd * sizeof(float), g_stream));
        return;
    }
    if (n_hits > INKLING2_MAX_HITS) {
        fprintf(stderr, "[INKLING2 GPU] hit_experts_eval: n_hits=%d exceeds max %d\n", n_hits, INKLING2_MAX_HITS);
        abort();
    }
    if (exps_type == INKLING2_GGML_TYPE_NVFP4) {
        inkling2_gpu_init_luts();
        if (n_embd % 64 != 0 || ffn_dim % 64 != 0) {
            fprintf(stderr, "[INKLING2 GPU] hit_experts_eval NVFP4: dims (%d, %d) must be multiples of 64\n", n_embd, ffn_dim);
            abort();
        }
    } else if (exps_type == (int)GGML_TYPE_Q8_0) {
        if (n_embd % QK8_0 != 0 || ffn_dim % QK8_0 != 0) {
            fprintf(stderr, "[INKLING2 GPU] hit_experts_eval Q8_0: dims (%d, %d) must be multiples of 32\n", n_embd, ffn_dim);
            abort();
        }
    } else {
        fprintf(stderr, "[INKLING2 GPU] hit_experts_eval: unsupported exps_type=%d\n", exps_type);
        abort();
    }

    inkling2_hit_args_t args;
    args.n_hits = n_hits;
    for (int i = 0; i < n_hits; ++i) {
        args.d_gu[i]         = h_d_gu[i];
        args.d_down[i]       = h_d_down[i];
        args.scale_gu[i]     = h_scale_gu ? h_scale_gu[i] : 1.0f;
        args.scale_down_w[i] = (h_scale_down ? h_scale_down[i] : 1.0f) * h_w[i];
    }

    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid_gu((unsigned)((ffn_dim + RPB - 1) / RPB), (unsigned)n_hits, 1);
    dim3 grid_dn((unsigned)((n_embd  + RPB - 1) / RPB), 1, 1);

    if (exps_type == INKLING2_GGML_TYPE_NVFP4) {
        inkling2_hit_gate_up_situ_kernel<RPB, true><<<grid_gu, block, 0, g_stream>>>(
            args, d_x, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
        CUDA_CHECK_LAST();
        inkling2_hit_down_sum_kernel<RPB, true><<<grid_dn, block, 0, g_stream>>>(
            args, d_act_scratch, d_out, ffn_dim, n_embd);
        CUDA_CHECK_LAST();
    } else {
        inkling2_hit_gate_up_situ_kernel<RPB, false><<<grid_gu, block, 0, g_stream>>>(
            args, d_x, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
        CUDA_CHECK_LAST();
        inkling2_hit_down_sum_kernel<RPB, false><<<grid_dn, block, 0, g_stream>>>(
            args, d_act_scratch, d_out, ffn_dim, n_embd);
        CUDA_CHECK_LAST();
    }
}

template <int ROWS_PER_BLOCK, bool IS_NVFP4>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_hit_gate_up_situ_q8_1_kernel(
        inkling2_hit_args_t args,
        const inkling2_block_q8_1 * __restrict__ xq8,
        float * __restrict__ act_out,
        int n_embd,
        int ffn_dim,
        float situ_beta,
        float situ_linear_beta) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= ffn_dim) return;
    const int k    = blockIdx.y;
    const int lane = threadIdx.x;
    const float sc = args.scale_gu[k];

    float g_dot = 0.0f, u_dot = 0.0f;
    if (IS_NVFP4) {
        const int nblk = n_embd / QK_NVFP4;
        const inkling2_block_nvfp4 *base = (const inkling2_block_nvfp4 *)args.d_gu[k];
        const inkling2_block_nvfp4 *rg   = base + (size_t)row * nblk;
        const inkling2_block_nvfp4 *ru   = base + (size_t)(ffn_dim + row) * nblk;
        constexpr int vdr = INKLING2_VDR_NVFP4_Q8_1;
        constexpr int tpsb = INKLING2_QI_NVFP4 / vdr;
        constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI_NVFP4;
        const int kqs = vdr * (lane % tpsb);
        for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
            const inkling2_block_q8_1 *xk = xq8 + kbx * 2;
            g_dot += vec_dot_nvfp4_q8_1_c(rg + kbx, xk, kqs);
            u_dot += vec_dot_nvfp4_q8_1_c(ru + kbx, xk, kqs);
        }
    } else {
        const int nblk = n_embd / QK8_0;
        const block_q8_0 *base = (const block_q8_0 *)args.d_gu[k];
        const block_q8_0 *rg   = base + (size_t)row * nblk;
        const block_q8_0 *ru   = base + (size_t)(ffn_dim + row) * nblk;
        constexpr int vdr = INKLING2_VDR_Q8_0_Q8_1;
        constexpr int tpsb = INKLING2_QI8_0 / vdr;
        constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI8_0;
        const int kqs = vdr * (lane % tpsb);
        for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
            const inkling2_block_q8_1 *xk = xq8 + kbx;
            g_dot += vec_dot_q8_0_q8_1_c(rg + kbx, xk, kqs);
            u_dot += vec_dot_q8_0_q8_1_c(ru + kbx, xk, kqs);
        }
    }
    g_dot = warp_reduce_sum_f(g_dot);
    u_dot = warp_reduce_sum_f(u_dot);

    if (lane == 0) {
        act_out[(size_t)k * ffn_dim + row] = situ_act(g_dot * sc, u_dot * sc, situ_beta, situ_linear_beta);
    }
}

template <int ROWS_PER_BLOCK, bool IS_NVFP4>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_hit_down_sum_q8_1_kernel(
        inkling2_hit_args_t args,
        const inkling2_block_q8_1 * __restrict__ act_q8,
        float * __restrict__ out,
        int ffn_dim,
        int n_embd) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= n_embd) return;
    const int lane = threadIdx.x;
    const int nblk_q8 = ffn_dim / INKLING2_QK8_1;

    float total = 0.0f;
    for (int k = 0; k < args.n_hits; ++k) {
        const inkling2_block_q8_1 *ak = act_q8 + (size_t)k * nblk_q8;
        float dot = 0.0f;
        if (IS_NVFP4) {
            const int nblk = ffn_dim / QK_NVFP4;
            const inkling2_block_nvfp4 *rw = (const inkling2_block_nvfp4 *)args.d_down[k] + (size_t)row * nblk;
            dot = nvfp4_row_dot_q8_1_warp(rw, ak, nblk, lane);
        } else {
            const int nblk = ffn_dim / QK8_0;
            const block_q8_0 *rw = (const block_q8_0 *)args.d_down[k] + (size_t)row * nblk;
            constexpr int vdr = INKLING2_VDR_Q8_0_Q8_1;
            constexpr int tpsb = INKLING2_QI8_0 / vdr;
            constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI8_0;
            const int kqs = vdr * (lane % tpsb);
            for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
                dot += vec_dot_q8_0_q8_1_c(rw + kbx, ak + kbx, kqs);
            }
            dot = warp_reduce_sum_f(dot);
        }
        if (lane == 0) {
            total += dot * args.scale_down_w[k];
        }
    }

    if (lane == 0) {
        out[row] = total;
    }
}

void inkling2_hit_experts_eval_q8_1(
        int                exps_type,
        const float       *d_x,
        const void        *d_xq8,
        int                n_hits,
        const void *const *h_d_gu,
        const void *const *h_d_down,
        const float       *h_scale_gu,
        const float       *h_scale_down,
        const float       *h_w,
        float             *d_act_scratch,
        void              *d_act_q8_scratch,
        float             *d_out,
        int                n_embd,
        int                ffn_dim,
        float              situ_beta,
        float              situ_linear_beta) {
    if (!d_xq8) {
        inkling2_hit_experts_eval(
            exps_type, d_x, n_hits, h_d_gu, h_d_down,
            h_scale_gu, h_scale_down, h_w, d_act_scratch, d_out,
            n_embd, ffn_dim, situ_beta, situ_linear_beta);
        return;
    }
    if (n_hits <= 0) {
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, (size_t)n_embd * sizeof(float), g_stream));
        return;
    }
    if (n_hits > INKLING2_MAX_HITS) {
        fprintf(stderr, "[INKLING2 GPU] hit_experts_eval_q8_1: n_hits=%d exceeds max %d\n", n_hits, INKLING2_MAX_HITS);
        abort();
    }
    if (exps_type == INKLING2_GGML_TYPE_NVFP4) {
        if (n_embd % 64 != 0 || ffn_dim % 64 != 0) {
            fprintf(stderr, "[INKLING2 GPU] hit_experts_eval_q8_1 NVFP4: dims (%d, %d) must be multiples of 64\n", n_embd, ffn_dim);
            abort();
        }
    } else if (exps_type == (int)GGML_TYPE_Q8_0) {
        if (n_embd % QK8_0 != 0 || ffn_dim % QK8_0 != 0) {
            fprintf(stderr, "[INKLING2 GPU] hit_experts_eval_q8_1 Q8_0: dims (%d, %d) must be multiples of 32\n", n_embd, ffn_dim);
            abort();
        }
    } else {
        fprintf(stderr, "[INKLING2 GPU] hit_experts_eval_q8_1: unsupported exps_type=%d\n", exps_type);
        abort();
    }

    inkling2_hit_args_t args;
    args.n_hits = n_hits;
    for (int i = 0; i < n_hits; ++i) {
        args.d_gu[i]         = h_d_gu[i];
        args.d_down[i]       = h_d_down[i];
        args.scale_gu[i]     = h_scale_gu ? h_scale_gu[i] : 1.0f;
        args.scale_down_w[i] = (h_scale_down ? h_scale_down[i] : 1.0f) * h_w[i];
    }

    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid_gu((unsigned)((ffn_dim + RPB - 1) / RPB), (unsigned)n_hits, 1);
    dim3 grid_dn((unsigned)((n_embd  + RPB - 1) / RPB), 1, 1);

    if (exps_type == INKLING2_GGML_TYPE_NVFP4) {
        inkling2_hit_gate_up_situ_q8_1_kernel<RPB, true><<<grid_gu, block, 0, g_stream>>>(
            args, (const inkling2_block_q8_1 *)d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
        CUDA_CHECK_LAST();
        inkling2_quantize_q8_1(d_act_scratch, d_act_q8_scratch, n_hits * ffn_dim);
        inkling2_hit_down_sum_q8_1_kernel<RPB, true><<<grid_dn, block, 0, g_stream>>>(
            args, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_out, ffn_dim, n_embd);
        CUDA_CHECK_LAST();
    } else {
        inkling2_hit_gate_up_situ_q8_1_kernel<RPB, false><<<grid_gu, block, 0, g_stream>>>(
            args, (const inkling2_block_q8_1 *)d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
        CUDA_CHECK_LAST();
        inkling2_quantize_q8_1(d_act_scratch, d_act_q8_scratch, n_hits * ffn_dim);
        inkling2_hit_down_sum_q8_1_kernel<RPB, false><<<grid_dn, block, 0, g_stream>>>(
            args, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_out, ffn_dim, n_embd);
        CUDA_CHECK_LAST();
    }
}

// -----------------------------------------------------------------------------
// Vector add
// -----------------------------------------------------------------------------
__global__ void inkling2_add_vec_kernel(
        const float * __restrict__ a,
        const float * __restrict__ b,
        float * __restrict__ out,
        int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

void inkling2_add_vec_f32(const float *d_a, const float *d_b, float *d_out, int n) {
    const int threads = 256;
    const int blocks  = (n + threads - 1) / threads;
    inkling2_add_vec_kernel<<<blocks, threads, 0, g_stream>>>(d_a, d_b, d_out, n);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// Final logit softcap + device argmax
// -----------------------------------------------------------------------------
__global__ void inkling2_softcap_block_max_kernel(
        float * __restrict__ logits,
        float * __restrict__ block_max,
        int * __restrict__ block_idx,
        int vocab_unpadded,
        float softcap) {
    const int i    = blockIdx.x * blockDim.x + threadIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v = -INFINITY;
    int   idx = i;
    if (i < vocab_unpadded) {
        v = logits[i];
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
            logits[i] = v;
        }
    }

#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, v, mask, 32);
        int   oi = __shfl_xor_sync(0xffffffff, idx, mask, 32);
        if (ov > v || (ov == v && oi < idx)) {
            v   = ov;
            idx = oi;
        }
    }

    __shared__ float s_max[8];
    __shared__ int   s_idx[8];
    if (lane == 0) {
        s_max[warp] = v;
        s_idx[warp] = idx;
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
        block_max[blockIdx.x] = gm;
        block_idx[blockIdx.x] = gi;
    }
}

__global__ void inkling2_argmax_reduce_kernel(
        const float * __restrict__ block_max,
        const int * __restrict__ block_idx,
        int * __restrict__ best_token,
        int n_blocks) {
    float max_val  = -INFINITY;
    int   best_idx = 0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        const float v   = block_max[i];
        const int   idx = block_idx[i];
        if (v > max_val || (v == max_val && idx < best_idx)) {
            max_val  = v;
            best_idx = idx;
        }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, max_val, mask, 32);
        int   oi = __shfl_xor_sync(0xffffffff, best_idx, mask, 32);
        if (ov > max_val || (ov == max_val && oi < best_idx)) {
            max_val  = ov;
            best_idx = oi;
        }
    }

    __shared__ float s_max[8];
    __shared__ int   s_idx[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_max[warp] = max_val;
        s_idx[warp] = best_idx;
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
        *best_token = gi;
    }
}

void inkling2_logit_softcap_argmax_f32(
        float *d_logits,
        float *d_block_max,
        int   *d_block_idx,
        int   *d_best_token,
        int    vocab_unpadded,
        float  softcap) {
    const int threads = 256;
    const int blocks  = (vocab_unpadded + threads - 1) / threads;
    inkling2_softcap_block_max_kernel<<<blocks, threads, 0, g_stream>>>(
        d_logits, d_block_max, d_block_idx, vocab_unpadded, softcap);
    CUDA_CHECK_LAST();
    inkling2_argmax_reduce_kernel<<<1, 256, 0, g_stream>>>(
        d_block_max, d_block_idx, d_best_token, blocks);
    CUDA_CHECK_LAST();
}

// =============================================================================
// Batched (`ncols`) shared-weight kernels (2 <= ncols <= 8 + ncols == 1 fallback)
// =============================================================================

#define INKLING2_MAX_UNIQUE_HITS 64
#define INKLING2_MAX_NCOLS       8

// -----------------------------------------------------------------------------
// 1. Batch Q8_1 quantization
// -----------------------------------------------------------------------------
void inkling2_quantize_q8_1_ncols(const float *d_x, void *d_xq8, int dim, int ncols) {
    if (ncols <= 0 || dim <= 0) return;
    if (dim % INKLING2_QK8_1 != 0) {
        fprintf(stderr, "[INKLING2 GPU] quantize_q8_1_ncols: dim=%d not divisible by 32\n", dim);
        abort();
    }
    inkling2_quantize_q8_1(d_x, d_xq8, dim * ncols);
}

// -----------------------------------------------------------------------------
// 2. Shared-weight multi-column Q8_0 MMVQ, Q8_0 F32, BF16 F32, and F32 F32
// -----------------------------------------------------------------------------
struct q8_0_decoded_kqs_t {
    int   v[INKLING2_VDR_Q8_0_Q8_1];
    float dw;
};

static __device__ __forceinline__ q8_0_decoded_kqs_t load_q8_0_kqs(
        const block_q8_0 * __restrict__ bq8_0, int kqs) {
    q8_0_decoded_kqs_t out;
#pragma unroll
    for (int i = 0; i < INKLING2_VDR_Q8_0_Q8_1; ++i) {
        out.v[i] = get_int_b2_c(bq8_0->qs, kqs + i);
    }
    out.dw = half_bits_to_f32(bq8_0->d);
    return out;
}

static __device__ __forceinline__ float dot_q8_0_decoded_q8_1(
        const q8_0_decoded_kqs_t &w,
        const inkling2_block_q8_1 * __restrict__ bq8_1,
        int kqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < INKLING2_VDR_Q8_0_Q8_1; ++i) {
        sumi = __dp4a(w.v[i], get_int_b4_c(bq8_1->qs, kqs + i), sumi);
    }
    return w.dw * __low2float(bq8_1->ds) * (float)sumi;
}

template <int ROWS_PER_BLOCK, int NCOLS>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_mat_vec_q8_0_q8_1_ncols_kernel(
        const block_q8_0 * __restrict__ w,
        const inkling2_block_q8_1 * __restrict__ x,
        float * __restrict__ y,
        int nblk,
        int out_dim) {
    constexpr int vdr = INKLING2_VDR_Q8_0_Q8_1;
    constexpr int tpsb = INKLING2_QI8_0 / vdr;
    constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI8_0;

    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;

    const block_q8_0 * __restrict__ rw = w + (size_t)row * nblk;
    const int kqs = vdr * (lane % tpsb);

    float tmp[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) tmp[c] = 0.0f;

    for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
        const q8_0_decoded_kqs_t bw = load_q8_0_kqs(rw + kbx, kqs);
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            tmp[c] += dot_q8_0_decoded_q8_1(bw, x + (size_t)c * nblk + kbx, kqs);
        }
    }
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        const float s = warp_reduce_sum_f(tmp[c]);
        if (lane == 0) {
            y[(size_t)c * out_dim + row] = s;
        }
    }
}

template <int NCOLS>
static void launch_mat_vec_q8_0_q8_1_ncols(
        const block_q8_0 *w, const inkling2_block_q8_1 *x, float *y, int nblk, int out_dim) {
    if (out_dim >= 65536) {
        constexpr int RPB = 8;
        dim3 block(32, RPB, 1);
        dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
        inkling2_mat_vec_q8_0_q8_1_ncols_kernel<RPB, NCOLS><<<grid, block, 0, g_stream>>>(
            w, x, y, nblk, out_dim);
    } else {
        constexpr int RPB = 4;
        dim3 block(32, RPB, 1);
        dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
        inkling2_mat_vec_q8_0_q8_1_ncols_kernel<RPB, NCOLS><<<grid, block, 0, g_stream>>>(
            w, x, y, nblk, out_dim);
    }
    CUDA_CHECK_LAST();
}

void inkling2_mat_vec_q8_0_q8_1_ncols(
        const void *d_w, const void *d_xq8, float *d_y, int in_dim, int out_dim, int ncols) {
    if (ncols <= 0 || out_dim <= 0) return;
    if (in_dim % QK8_0 != 0) {
        fprintf(stderr, "[INKLING2 GPU] mat_vec_q8_0_q8_1_ncols: in_dim=%d not divisible by 32\n", in_dim);
        abort();
    }
    const int nblk = in_dim / QK8_0;
    const block_q8_0 *w = (const block_q8_0 *)d_w;
    const inkling2_block_q8_1 *x = (const inkling2_block_q8_1 *)d_xq8;
    float *y = d_y;
    int rem = ncols;
    while (rem > 0) {
        int step = (rem > INKLING2_MAX_NCOLS) ? INKLING2_MAX_NCOLS : rem;
        switch (step) {
            case 1: inkling2_mat_vec_q8_0_q8_1(w, x, y, in_dim, out_dim); break;
            case 2: launch_mat_vec_q8_0_q8_1_ncols<2>(w, x, y, nblk, out_dim); break;
            case 3: launch_mat_vec_q8_0_q8_1_ncols<3>(w, x, y, nblk, out_dim); break;
            case 4: launch_mat_vec_q8_0_q8_1_ncols<4>(w, x, y, nblk, out_dim); break;
            case 5: launch_mat_vec_q8_0_q8_1_ncols<5>(w, x, y, nblk, out_dim); break;
            case 6: launch_mat_vec_q8_0_q8_1_ncols<6>(w, x, y, nblk, out_dim); break;
            case 7: launch_mat_vec_q8_0_q8_1_ncols<7>(w, x, y, nblk, out_dim); break;
            case 8: launch_mat_vec_q8_0_q8_1_ncols<8>(w, x, y, nblk, out_dim); break;
        }
        x += (size_t)step * nblk;
        y += (size_t)step * out_dim;
        rem -= step;
    }
}

template <int ROWS_PER_BLOCK, int NCOLS>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_mat_vec_q8_0_f32_ncols_kernel(
        const block_q8_0 * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        int nblk,
        int in_dim,
        int out_dim) {
    const int row  = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const block_q8_0 * __restrict__ rw = w + (size_t)row * nblk;

    float sum[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) sum[c] = 0.0f;

    for (int b = 0; b < nblk; ++b) {
        const block_q8_0 *blk = rw + b;
        const float wv = half_bits_to_f32(blk->d) * (float)blk->qs[lane];
        const int xoff = b * QK8_0 + lane;
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            sum[c] = fmaf(wv, x[(size_t)c * in_dim + xoff], sum[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        const float s = warp_reduce_sum_f(sum[c]);
        if (lane == 0) {
            y[(size_t)c * out_dim + row] = s;
        }
    }
}

template <int NCOLS>
static void launch_mat_vec_q8_0_f32_ncols(
        const block_q8_0 *w, const float *x, float *y, int nblk, int in_dim, int out_dim) {
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
    inkling2_mat_vec_q8_0_f32_ncols_kernel<RPB, NCOLS><<<grid, block, 0, g_stream>>>(
        w, x, y, nblk, in_dim, out_dim);
    CUDA_CHECK_LAST();
}

void inkling2_mat_vec_q8_0_f32_ncols(
        const void *d_w, const float *d_x, float *d_y, int in_dim, int out_dim, int ncols) {
    if (ncols <= 0 || out_dim <= 0) return;
    if (in_dim % QK8_0 != 0) {
        fprintf(stderr, "[INKLING2 GPU] mat_vec_q8_0_f32_ncols: in_dim=%d not divisible by 32\n", in_dim);
        abort();
    }
    const int nblk = in_dim / QK8_0;
    const block_q8_0 *w = (const block_q8_0 *)d_w;
    const float *x = d_x;
    float *y = d_y;
    int rem = ncols;
    while (rem > 0) {
        int step = (rem > INKLING2_MAX_NCOLS) ? INKLING2_MAX_NCOLS : rem;
        switch (step) {
            case 1: inkling2_mat_vec_q8_0_f32(w, x, y, in_dim, out_dim); break;
            case 2: launch_mat_vec_q8_0_f32_ncols<2>(w, x, y, nblk, in_dim, out_dim); break;
            case 3: launch_mat_vec_q8_0_f32_ncols<3>(w, x, y, nblk, in_dim, out_dim); break;
            case 4: launch_mat_vec_q8_0_f32_ncols<4>(w, x, y, nblk, in_dim, out_dim); break;
            case 5: launch_mat_vec_q8_0_f32_ncols<5>(w, x, y, nblk, in_dim, out_dim); break;
            case 6: launch_mat_vec_q8_0_f32_ncols<6>(w, x, y, nblk, in_dim, out_dim); break;
            case 7: launch_mat_vec_q8_0_f32_ncols<7>(w, x, y, nblk, in_dim, out_dim); break;
            case 8: launch_mat_vec_q8_0_f32_ncols<8>(w, x, y, nblk, in_dim, out_dim); break;
        }
        x += (size_t)step * in_dim;
        y += (size_t)step * out_dim;
        rem -= step;
    }
}

template <int ROWS_PER_BLOCK, int NCOLS>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_mat_vec_bf16_f32_ncols_kernel(
        const uint16_t * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        int in_dim,
        int out_dim) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const uint16_t * __restrict__ rw = w + (size_t)row * in_dim;

    float sum[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) sum[c] = 0.0f;

    for (int i = lane; i < in_dim; i += 32) {
        const float wv = bf16_bits_to_f32(rw[i]);
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            sum[c] = fmaf(wv, x[(size_t)c * in_dim + i], sum[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        const float s = warp_reduce_sum_f(sum[c]);
        if (lane == 0) {
            y[(size_t)c * out_dim + row] = s;
        }
    }
}

template <int NCOLS>
static void launch_mat_vec_bf16_f32_ncols(
        const uint16_t *w, const float *x, float *y, int in_dim, int out_dim) {
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
    inkling2_mat_vec_bf16_f32_ncols_kernel<RPB, NCOLS><<<grid, block, 0, g_stream>>>(
        w, x, y, in_dim, out_dim);
    CUDA_CHECK_LAST();
}

void inkling2_mat_vec_bf16_f32_ncols(
        const void *d_w, const float *d_x, float *d_y, int in_dim, int out_dim, int ncols) {
    if (ncols <= 0 || out_dim <= 0) return;
    const uint16_t *w = (const uint16_t *)d_w;
    const float *x = d_x;
    float *y = d_y;
    int rem = ncols;
    while (rem > 0) {
        int step = (rem > INKLING2_MAX_NCOLS) ? INKLING2_MAX_NCOLS : rem;
        switch (step) {
            case 1: inkling2_mat_vec_bf16_f32(w, x, y, in_dim, out_dim); break;
            case 2: launch_mat_vec_bf16_f32_ncols<2>(w, x, y, in_dim, out_dim); break;
            case 3: launch_mat_vec_bf16_f32_ncols<3>(w, x, y, in_dim, out_dim); break;
            case 4: launch_mat_vec_bf16_f32_ncols<4>(w, x, y, in_dim, out_dim); break;
            case 5: launch_mat_vec_bf16_f32_ncols<5>(w, x, y, in_dim, out_dim); break;
            case 6: launch_mat_vec_bf16_f32_ncols<6>(w, x, y, in_dim, out_dim); break;
            case 7: launch_mat_vec_bf16_f32_ncols<7>(w, x, y, in_dim, out_dim); break;
            case 8: launch_mat_vec_bf16_f32_ncols<8>(w, x, y, in_dim, out_dim); break;
        }
        x += (size_t)step * in_dim;
        y += (size_t)step * out_dim;
        rem -= step;
    }
}

template <int ROWS_PER_BLOCK, int NCOLS>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_mat_vec_f32_f32_ncols_kernel(
        const float * __restrict__ w,
        const float * __restrict__ x,
        float * __restrict__ y,
        int in_dim,
        int out_dim) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const float * __restrict__ rw = w + (size_t)row * in_dim;

    float sum[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) sum[c] = 0.0f;

    for (int i = lane; i < in_dim; i += 32) {
        const float wv = rw[i];
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            sum[c] = fmaf(wv, x[(size_t)c * in_dim + i], sum[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        const float s = warp_reduce_sum_f(sum[c]);
        if (lane == 0) {
            y[(size_t)c * out_dim + row] = s;
        }
    }
}

template <int NCOLS>
static void launch_mat_vec_f32_f32_ncols(
        const float *w, const float *x, float *y, int in_dim, int out_dim) {
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
    inkling2_mat_vec_f32_f32_ncols_kernel<RPB, NCOLS><<<grid, block, 0, g_stream>>>(
        w, x, y, in_dim, out_dim);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// 3. Batched depth attention residual: mix_blocks_f32_ncols
// -----------------------------------------------------------------------------
__global__ void inkling2_mix_score_ncols_kernel(
        inkling2_ptr_list_t states,
        const float * __restrict__ query,
        float * __restrict__ inv_rms_out,
        float * __restrict__ scores_out,
        int n_embd,
        int n_queries,
        float eps) {
    const int s    = blockIdx.x;
    const int c    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    const float *xs = states.ptrs[s] + (size_t)c * n_embd;
    float sq = 0.0f;
    float qdot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float xv = xs[i];
        sq = fmaf(xv, xv, sq);
        for (int q = 0; q < n_queries; ++q) {
            qdot[q] = fmaf(xv, query[(size_t)q * n_embd + i], qdot[q]);
        }
    }

    sq = warp_reduce_sum_f(sq);
    for (int q = 0; q < n_queries; ++q) {
        qdot[q] = warp_reduce_sum_f(qdot[q]);
    }

    __shared__ float s_sq[8];
    __shared__ float s_qd[4][8];
    if (lane == 0) {
        s_sq[warp] = sq;
        for (int q = 0; q < n_queries; ++q) {
            s_qd[q][warp] = qdot[q];
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int N = states.count;
        float tot_sq = 0.0f;
        for (int k = 0; k < nwarps; ++k) tot_sq += s_sq[k];
        const float inv_rms = rsqrtf(tot_sq / (float)n_embd + eps);
        const float scale   = inv_rms * rsqrtf((float)n_embd);
        inv_rms_out[(size_t)c * N + s] = inv_rms;
        for (int q = 0; q < n_queries; ++q) {
            float tot_dot = 0.0f;
            for (int k = 0; k < nwarps; ++k) tot_dot += s_qd[q][k];
            scores_out[((size_t)c * n_queries + q) * N + s] = tot_dot * scale;
        }
    }
}

__global__ void inkling2_mix_combine_ncols_kernel(
        inkling2_ptr_list_t states,
        const float * __restrict__ inv_rms,
        const float * __restrict__ scores,
        float * __restrict__ out,
        int n_embd,
        int n_queries,
        int ncols) {
    const int q   = blockIdx.x;
    const int c   = blockIdx.y;
    const int tid = threadIdx.x;
    const int N   = states.count;

    __shared__ float s_w[INKLING2_MAX_MIX_STATES];
    if (tid == 0) {
        const float *ir = inv_rms + (size_t)c * N;
        const float *sc = scores + ((size_t)c * n_queries + q) * N;
        float m = sc[0];
        for (int s = 1; s < N; ++s) {
            if (sc[s] > m) m = sc[s];
        }
        float sum = 0.0f;
        for (int s = 0; s < N; ++s) {
            float e = expf(sc[s] - m);
            s_w[s] = e;
            sum += e;
        }
        const float inv_sum = 1.0f / sum;
        for (int s = 0; s < N; ++s) {
            s_w[s] = s_w[s] * inv_sum * ir[s];
        }
    }
    __syncthreads();

    float *oq = out + ((size_t)q * ncols + c) * n_embd;
    const size_t col_off = (size_t)c * n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < N; ++s) {
            acc = fmaf(s_w[s], states.ptrs[s][col_off + i], acc);
        }
        oq[i] = acc;
    }
}

void inkling2_mix_blocks_f32_ncols(
        const float *const *h_states,
        int                 n_states,
        const float        *d_query,
        float              *d_out,
        float              *d_scratch,
        int                 n_embd,
        int                 n_queries,
        float               eps,
        int                 ncols) {
    if (ncols <= 0) return;
    if (ncols == 1) {
        inkling2_mix_blocks_f32(h_states, n_states, d_query, d_out, d_scratch, n_embd, n_queries, eps);
        return;
    }
    if (n_states <= 0 || n_states > INKLING2_MAX_MIX_STATES || n_queries <= 0 || n_queries > 4) {
        fprintf(stderr, "[INKLING2 GPU] mix_blocks_f32_ncols: invalid n_states=%d n_queries=%d\n", n_states, n_queries);
        abort();
    }
    inkling2_ptr_list_t list;
    list.count = n_states;
    for (int s = 0; s < n_states; ++s) {
        list.ptrs[s] = h_states[s];
    }
    float *d_inv_rms = d_scratch;
    float *d_scores  = d_scratch + (size_t)ncols * n_states;
    dim3 grid_score((unsigned)n_states, (unsigned)ncols, 1);
    inkling2_mix_score_ncols_kernel<<<grid_score, 256, 0, g_stream>>>(
        list, d_query, d_inv_rms, d_scores, n_embd, n_queries, eps);
    CUDA_CHECK_LAST();
    dim3 grid_comb((unsigned)n_queries, (unsigned)ncols, 1);
    inkling2_mix_combine_ncols_kernel<<<grid_comb, 256, 0, g_stream>>>(
        list, d_inv_rms, d_scores, d_out, n_embd, n_queries, ncols);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// 4. Batched loop control: loop_control_f32_ncols
// -----------------------------------------------------------------------------
__global__ void inkling2_loop_dual_rmsnorm_ncols_kernel(
        const float * __restrict__ cur,
        const float * __restrict__ msg,
        float * __restrict__ gate,
        int n_embd,
        float eps) {
    const int which = blockIdx.x;
    const int c     = blockIdx.y;
    const float *xv = ((which == 0) ? cur : msg) + (size_t)c * n_embd;
    float       *ov = gate + (size_t)c * (2 * n_embd) + (size_t)which * n_embd;
    inkling2_rmsnorm_block_impl(xv, nullptr, ov, n_embd, eps);
}

template <int ROWS_PER_BLOCK, int NCOLS>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_loop_control_epilogue_ncols_kernel(
        const float * __restrict__ cur,
        const float * __restrict__ msg,
        const float * __restrict__ h,
        const float * __restrict__ ctrl_gain,
        const float * __restrict__ ctrl_forget,
        float * __restrict__ out,
        int n_embd,
        int gate_rank) {
    const int row  = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= n_embd) return;
    const int lane = threadIdx.x;

    const float *wg = ctrl_gain   + (size_t)row * gate_rank;
    const float *wf = ctrl_forget + (size_t)row * gate_rank;

    float dg[NCOLS];
    float df[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        dg[c] = 0.0f;
        df[c] = 0.0f;
    }

    for (int i = lane; i < gate_rank; i += 32) {
        const float wgi = wg[i];
        const float wfi = wf[i];
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const float hi = h[(size_t)c * gate_rank + i];
            dg[c] = fmaf(wgi, hi, dg[c]);
            df[c] = fmaf(wfi, hi, df[c]);
        }
    }

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        const float sg = warp_reduce_sum_f(dg[c]);
        const float sf = warp_reduce_sum_f(df[c]);
        if (lane == 0) {
            const float gain   = tanhf(sg);
            const float forget = tanhf(sf);
            const size_t idx   = (size_t)c * n_embd + row;
            const float cc = cur[idx];
            const float mm = msg[idx];
            out[idx] = (cc - forget * cc) + gain * mm;
        }
    }
}

template <int NCOLS>
static void launch_loop_control_ncols(
        const float *d_cur,
        const float *d_msg,
        const float *d_ctrl_down,
        const float *d_ctrl_gain,
        const float *d_ctrl_forget,
        float       *d_out,
        float       *d_scratch,
        int          n_embd,
        int          gate_rank,
        float        eps) {
    float *d_gate = d_scratch;
    float *d_h    = d_scratch + (size_t)NCOLS * 2 * n_embd;

    dim3 grid_norm(2, NCOLS, 1);
    inkling2_loop_dual_rmsnorm_ncols_kernel<<<grid_norm, 256, 0, g_stream>>>(
        d_cur, d_msg, d_gate, n_embd, eps);
    CUDA_CHECK_LAST();

    launch_mat_vec_f32_f32_ncols<NCOLS>(d_ctrl_down, d_gate, d_h, 2 * n_embd, gate_rank);

    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((n_embd + RPB - 1) / RPB), 1, 1);
    inkling2_loop_control_epilogue_ncols_kernel<RPB, NCOLS><<<grid, block, 0, g_stream>>>(
        d_cur, d_msg, d_h, d_ctrl_gain, d_ctrl_forget, d_out, n_embd, gate_rank);
    CUDA_CHECK_LAST();
}

void inkling2_loop_control_f32_ncols(
        const float *d_cur,
        const float *d_msg,
        const float *d_ctrl_down,
        const float *d_ctrl_gain,
        const float *d_ctrl_forget,
        float       *d_out,
        float       *d_scratch,
        int          n_embd,
        int          gate_rank,
        float        eps,
        int          ncols) {
    if (ncols <= 0) return;
    const float *cur = d_cur;
    const float *msg = d_msg;
    float *out = d_out;
    int rem = ncols;
    while (rem > 0) {
        int step = (rem > INKLING2_MAX_NCOLS) ? INKLING2_MAX_NCOLS : rem;
        switch (step) {
            case 1:
                inkling2_loop_control_f32(cur, msg, d_ctrl_down, d_ctrl_gain, d_ctrl_forget,
                                          out, d_scratch, n_embd, gate_rank, eps);
                break;
            case 2: launch_loop_control_ncols<2>(cur, msg, d_ctrl_down, d_ctrl_gain, d_ctrl_forget, out, d_scratch, n_embd, gate_rank, eps); break;
            case 3: launch_loop_control_ncols<3>(cur, msg, d_ctrl_down, d_ctrl_gain, d_ctrl_forget, out, d_scratch, n_embd, gate_rank, eps); break;
            case 4: launch_loop_control_ncols<4>(cur, msg, d_ctrl_down, d_ctrl_gain, d_ctrl_forget, out, d_scratch, n_embd, gate_rank, eps); break;
            case 5: launch_loop_control_ncols<5>(cur, msg, d_ctrl_down, d_ctrl_gain, d_ctrl_forget, out, d_scratch, n_embd, gate_rank, eps); break;
            case 6: launch_loop_control_ncols<6>(cur, msg, d_ctrl_down, d_ctrl_gain, d_ctrl_forget, out, d_scratch, n_embd, gate_rank, eps); break;
            case 7: launch_loop_control_ncols<7>(cur, msg, d_ctrl_down, d_ctrl_gain, d_ctrl_forget, out, d_scratch, n_embd, gate_rank, eps); break;
            case 8: launch_loop_control_ncols<8>(cur, msg, d_ctrl_down, d_ctrl_gain, d_ctrl_forget, out, d_scratch, n_embd, gate_rank, eps); break;
        }
        cur += (size_t)step * n_embd;
        msg += (size_t)step * n_embd;
        out += (size_t)step * n_embd;
        rem -= step;
    }
}

// -----------------------------------------------------------------------------
// 5. Batched per-head L2 clip: l2_clip_heads_f32_ncols
// -----------------------------------------------------------------------------
__global__ void inkling2_l2_clip_heads_ncols_kernel(
        const float * __restrict__ x,
        const float * __restrict__ scale,
        float * __restrict__ out,
        int head_dim,
        int n_heads,
        float threshold,
        const float * __restrict__ d_tau_arr,
        int use_tau) {
    const int h    = blockIdx.x;
    const int c    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    const size_t head_off = (size_t)h * head_dim;
    const size_t col_off  = ((size_t)c * n_heads + h) * head_dim;
    const float *xh = x + col_off;
    const float *sh = scale ? (scale + head_off) : nullptr;
    float       *oh = out + col_off;

    float sq = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = xh[i];
        if (sh) v *= sh[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum_f(sq);

    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();

    __shared__ float s_factor;
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < nwarps; ++k) tot += s_warp[k];
        const float mult = (use_tau != 0 && d_tau_arr != nullptr) ? d_tau_arr[c] : 1.0f;
        s_factor = (threshold * mult) * rsqrtf(fmaxf(tot, threshold * threshold));
    }
    __syncthreads();

    const float fac = s_factor;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = xh[i];
        if (sh) v *= sh[i];
        oh[i] = v * fac;
    }
}

void inkling2_l2_clip_heads_f32_ncols(
        const float *d_x,
        const float *d_scale,
        float       *d_y,
        int          head_dim,
        int          n_heads,
        float        threshold,
        const float *d_tau_arr,
        int          use_tau,
        int          ncols) {
    if (ncols <= 0 || n_heads <= 0) return;
    if (ncols == 1) {
        inkling2_l2_clip_heads_f32_dev(d_x, d_scale, d_y, head_dim, n_heads, threshold, d_tau_arr, use_tau);
        return;
    }
    int threads = (head_dim <= 32) ? 32 : ((head_dim <= 128) ? 128 : 256);
    dim3 grid((unsigned)n_heads, (unsigned)ncols, 1);
    inkling2_l2_clip_heads_ncols_kernel<<<grid, threads, 0, g_stream>>>(
        d_x, d_scale, d_y, head_dim, n_heads, threshold, d_tau_arr, use_tau);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// 6. Sequential-across-columns shortconv step: shortconv_step_f32_ncols
// -----------------------------------------------------------------------------
__global__ void inkling2_shortconv_step_ncols_kernel(
        const float * __restrict__ cur,
        const float * __restrict__ weight,
        const float * __restrict__ dynamic,
        float * __restrict__ state,
        float * __restrict__ state_snaps,
        size_t snap_col_stride,
        float * __restrict__ out,
        int n_channels,
        int n_conv,
        int n_heads,
        int head_dim,
        float scale,
        int ncols) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= n_channels) return;

    const int n_past = n_conv - 1;
    float *sc = state + (size_t)ch * n_past;
    const float *wc = weight + (size_t)ch * n_conv;

    if (n_conv == 4) {
        float x0 = sc[0];
        float x1 = sc[1];
        float x2 = sc[2];
        const float w0 = wc[0];
        const float w1 = wc[1];
        const float w2 = wc[2];
        const float w3 = wc[3];
        const int h = dynamic ? (ch / head_dim) : 0;

        for (int c = 0; c < ncols; ++c) {
            const size_t ch_off = (size_t)c * n_channels + ch;
            const float xt = cur[ch_off];

            float conv_sum = x0 * w0 + x1 * w1 + x2 * w2 + xt * w3;
            if (dynamic) {
                const float *dyn = dynamic + ((size_t)c * n_heads + h) * 4;
                conv_sum += xt * dyn[0] + x2 * dyn[1] + x1 * dyn[2] + x0 * dyn[3];
            }

            x0 = x1;
            x1 = x2;
            x2 = xt;

            if (state_snaps) {
                float *sn = state_snaps + (size_t)c * snap_col_stride + (size_t)ch * 3;
                sn[0] = x0;
                sn[1] = x1;
                sn[2] = x2;
            }
            out[ch_off] = (xt + conv_sum) * scale;
        }
        sc[0] = x0;
        sc[1] = x1;
        sc[2] = x2;
    } else {
        float hist[8];
        for (int j = 0; j < n_past && j < 8; ++j) hist[j] = sc[j];
        const int h = dynamic ? (ch / head_dim) : 0;

        for (int c = 0; c < ncols; ++c) {
            const size_t ch_off = (size_t)c * n_channels + ch;
            const float xt = cur[ch_off];

            float conv_sum = xt * wc[n_conv - 1];
            for (int j = 0; j < n_past; ++j) {
                conv_sum += hist[j] * wc[j];
            }
            if (dynamic) {
                const float *dyn = dynamic + ((size_t)c * n_heads + h) * n_conv;
                conv_sum += xt * dyn[0];
                for (int lag = 1; lag < n_conv; ++lag) {
                    conv_sum += hist[n_past - lag] * dyn[lag];
                }
            }

            for (int j = 0; j < n_past - 1; ++j) hist[j] = hist[j + 1];
            if (n_past > 0) hist[n_past - 1] = xt;

            if (state_snaps) {
                float *sn = state_snaps + (size_t)c * snap_col_stride + (size_t)ch * n_past;
                for (int j = 0; j < n_past; ++j) sn[j] = hist[j];
            }
            out[ch_off] = (xt + conv_sum) * scale;
        }
        for (int j = 0; j < n_past; ++j) sc[j] = hist[j];
    }
}

void inkling2_shortconv_step_f32_ncols(
        const float *d_cur,
        const float *d_weight,
        const float *d_dynamic,
        float       *d_state,
        float       *d_state_snaps,
        size_t       snap_col_stride,
        float       *d_out,
        int          n_channels,
        int          n_conv,
        int          n_heads,
        int          ncols) {
    if (ncols <= 0 || n_channels <= 0) return;
    if (ncols == 1 && !d_state_snaps) {
        inkling2_shortconv_step_f32(d_cur, d_weight, d_dynamic, d_state, d_out, n_channels, n_conv, n_heads);
        return;
    }
    if (n_conv < 1 || n_conv > 9) {
        fprintf(stderr, "[INKLING2 GPU] shortconv_step_f32_ncols: unsupported n_conv=%d\n", n_conv);
        abort();
    }
    const int head_dim = (d_dynamic && n_heads > 0) ? (n_channels / n_heads) : n_channels;
    const float scale = 1.0f / sqrtf((float)((d_dynamic ? 2 : 1) * n_conv + 1));
    const int threads = 256;
    const int blocks  = (n_channels + threads - 1) / threads;
    inkling2_shortconv_step_ncols_kernel<<<blocks, threads, 0, g_stream>>>(
        d_cur, d_weight, d_dynamic, d_state, d_state_snaps, snap_col_stride,
        d_out, n_channels, n_conv, n_heads, head_dim, scale, ncols);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// 7. Multi-column causal attention: attn_f32_ncols
// -----------------------------------------------------------------------------
__global__ void inkling2_kv_write_f16_ncols_kernel(
        const float * __restrict__ k,
        const float * __restrict__ v,
        __half * __restrict__ k_cache,
        __half * __restrict__ v_cache,
        int n_head_kv,
        int head_dim,
        int kv_cap,
        int is_swa,
        int pos0,
        int ncols) {
    const int kv_h = blockIdx.x;
    const int c    = blockIdx.y;
    const int d    = threadIdx.x;
    if (kv_h >= n_head_kv || c >= ncols || d >= head_dim) return;
    if (is_swa && c < ncols - kv_cap) return;

    const int pos       = pos0 + c;
    const int write_idx = is_swa ? (pos % kv_cap) : pos;

    const size_t src_idx = ((size_t)c * n_head_kv + kv_h) * head_dim + d;
    const size_t dst_idx = ((size_t)kv_h * kv_cap + (size_t)write_idx) * head_dim + d;
    k_cache[dst_idx] = __float2half(k[src_idx]);
    v_cache[dst_idx] = __float2half(v[src_idx]);
}

template <int NCOLS>
__global__ void inkling2_attn_decode_f16_ncols_kernel(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ r,
        const float * __restrict__ rel_bias,
        const float * __restrict__ sinks,
        const float * __restrict__ gate,
        const __half * __restrict__ k_cache,
        const __half * __restrict__ v_cache,
        float * __restrict__ out,
        int n_head,
        int n_head_kv,
        int n_rel,
        int n_extent,
        int kv_cap,
        int pos0) {
    constexpr int HD = 128;
    constexpr int NW = 8;
    const int h = blockIdx.x;
    if (h >= n_head) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    const int kv_h = h / (n_head / n_head_kv);
    const float inv_sqrt_d = 1.0f / sqrtf((float)HD);

    __shared__ float s_R[NCOLS][32];
    __shared__ float s_q[NCOLS][HD];
    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_o[NW][HD];

    for (int idx = tid; idx < NCOLS * HD; idx += 256) {
        const int c = idx / HD;
        const int d = idx % HD;
        s_q[c][d] = q[((size_t)c * n_head + h) * HD + d];
    }
    for (int idx = tid; idx < NCOLS * n_rel; idx += 256) {
        const int c = idx / n_rel;
        const int d = idx % n_rel;
        s_R[c][d] = r[((size_t)c * n_head + h) * n_rel + d];
    }
    __syncthreads();

    const __half *k_base = k_cache + (size_t)kv_h * kv_cap * HD;
    const __half *v_base = v_cache + (size_t)kv_h * kv_cap * HD;

    float m_w[NCOLS], l_w[NCOLS];
    float o0[NCOLS], o1[NCOLS], o2[NCOLS], o3[NCOLS];
    float sink_h[NCOLS], r_lane[NCOLS];

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        m_w[c]    = (warp == 0) ? 0.0f : -INFINITY;
        l_w[c]    = (warp == 0) ? 1.0f : 0.0f;
        o0[c]     = 0.0f;
        o1[c]     = 0.0f;
        o2[c]     = 0.0f;
        o3[c]     = 0.0f;
        sink_h[c] = sinks[(size_t)c * n_head + h];
        r_lane[c] = (lane < n_rel) ? s_R[c][lane] : 0.0f;
    }

    const int max_kv_len = pos0 + NCOLS;
    for (int step = warp; step < max_kv_len; step += NW) {
        float k0, k1, k2, k3;
        float v0, v1, v2, v3;
        int min_c = 0;
        if (step < pos0) {
            const size_t off = (size_t)step * HD + lane;
            k0 = __half2float(k_base[off +  0]);
            k1 = __half2float(k_base[off + 32]);
            k2 = __half2float(k_base[off + 64]);
            k3 = __half2float(k_base[off + 96]);
            v0 = __half2float(v_base[off +  0]);
            v1 = __half2float(v_base[off + 32]);
            v2 = __half2float(v_base[off + 64]);
            v3 = __half2float(v_base[off + 96]);
        } else {
            min_c = step - pos0;
            const size_t kv_off = ((size_t)min_c * n_head_kv + kv_h) * HD + lane;
            k0 = __half2float(__float2half(k[kv_off +  0]));
            k1 = __half2float(__float2half(k[kv_off + 32]));
            k2 = __half2float(__float2half(k[kv_off + 64]));
            k3 = __half2float(__float2half(k[kv_off + 96]));
            v0 = __half2float(__float2half(v[kv_off +  0]));
            v1 = __half2float(__float2half(v[kv_off + 32]));
            v2 = __half2float(__float2half(v[kv_off + 64]));
            v3 = __half2float(__float2half(v[kv_off + 96]));
        }

#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (c >= min_c) {
                float kq_dot = s_q[c][lane +  0] * k0
                             + s_q[c][lane + 32] * k1
                             + s_q[c][lane + 64] * k2
                             + s_q[c][lane + 96] * k3;
                kq_dot = warp_reduce_sum_f(kq_dot);

                const int dist = (pos0 + c) - step;
                float rb = 0.0f;
                if (dist < n_extent && lane < n_rel) {
                    rb = rel_bias[(size_t)dist * n_rel + lane] * r_lane[c];
                }
                rb = warp_reduce_sum_f(rb);

                const float score  = kq_dot * inv_sqrt_d + rb - sink_h[c];
                const float m_next = fmaxf(m_w[c], score);
                const float alpha  = (l_w[c] > 0.0f) ? expf(m_w[c] - m_next) : 0.0f;
                const float beta   = expf(score - m_next);

                l_w[c] = fmaf(l_w[c], alpha, beta);
                o0[c]  = fmaf(o0[c], alpha, __fmul_rn(beta, v0));
                o1[c]  = fmaf(o1[c], alpha, __fmul_rn(beta, v1));
                o2[c]  = fmaf(o2[c], alpha, __fmul_rn(beta, v2));
                o3[c]  = fmaf(o3[c], alpha, __fmul_rn(beta, v3));
                m_w[c] = m_next;
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (lane == 0) {
            s_m[warp] = m_w[c];
            s_l[warp] = l_w[c];
        }
        s_o[warp][lane +  0] = o0[c];
        s_o[warp][lane + 32] = o1[c];
        s_o[warp][lane + 64] = o2[c];
        s_o[warp][lane + 96] = o3[c];
        __syncthreads();

        if (tid < HD) {
            float m_glob = s_m[0];
            for (int w = 1; w < NW; ++w) {
                if (s_l[w] > 0.0f && s_m[w] > m_glob) {
                    m_glob = s_m[w];
                }
            }
            float l_glob = 0.0f;
            float o_glob = 0.0f;
            for (int w = 0; w < NW; ++w) {
                if (s_l[w] > 0.0f) {
                    const float sc = expf(s_m[w] - m_glob);
                    l_glob += s_l[w] * sc;
                    o_glob += s_o[w][tid] * sc;
                }
            }
            const float out_val = o_glob / l_glob;
            const size_t idx    = ((size_t)c * n_head + h) * HD + tid;
            const float g_val   = 1.0f / (1.0f + expf(-gate[idx]));
            out[idx] = out_val * g_val;
        }
        __syncthreads();
    }
}

// SWA wraparound decode kernel: handles exact per-column ring_start when pos0 + ncols - 1 >= kv_cap,
// reading kv_pos < pos0 from cache (before kv_write) and kv_pos >= pos0 from input K/V with F16 rounding.
__global__ void inkling2_attn_decode_f16_swa_wrap_ncols_kernel(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ r,
        const float * __restrict__ rel_bias,
        const float * __restrict__ sinks,
        const float * __restrict__ gate,
        const __half * __restrict__ k_cache,
        const __half * __restrict__ v_cache,
        float * __restrict__ out,
        int n_head,
        int n_head_kv,
        int n_rel,
        int n_extent,
        int kv_cap,
        int pos0) {
    constexpr int HD = 128;
    constexpr int NW = 8;
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    if (h >= n_head) return;

    const int pos        = pos0 + c;
    const int kv_len     = min(pos + 1, kv_cap);
    const int ring_start = (pos >= kv_cap) ? (pos - kv_cap + 1) : 0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int kv_h = h / (n_head / n_head_kv);
    const float inv_sqrt_d = 1.0f / sqrtf((float)HD);
    const float sink_h = sinks[(size_t)c * n_head + h];

    __shared__ float s_R[32];
    if (tid < n_rel) {
        s_R[tid] = r[((size_t)c * n_head + h) * n_rel + tid];
    }
    __syncthreads();

    const float *qh = q + ((size_t)c * n_head + h) * HD;
    const float q0 = qh[lane +  0];
    const float q1 = qh[lane + 32];
    const float q2 = qh[lane + 64];
    const float q3 = qh[lane + 96];

    const __half *k_base = k_cache + (size_t)kv_h * kv_cap * HD;
    const __half *v_base = v_cache + (size_t)kv_h * kv_cap * HD;

    float m_w = (warp == 0) ? 0.0f : -INFINITY;
    float l_w = (warp == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const float r_lane = (lane < n_rel) ? s_R[lane] : 0.0f;

    for (int step = warp; step < kv_len; step += NW) {
        const int kv_pos = ring_start + step;
        float k0, k1, k2, k3;
        float v0, v1, v2, v3;
        if (kv_pos < pos0) {
            const int read_idx = kv_pos % kv_cap;
            const size_t off   = (size_t)read_idx * HD + lane;
            k0 = __half2float(k_base[off +  0]);
            k1 = __half2float(k_base[off + 32]);
            k2 = __half2float(k_base[off + 64]);
            k3 = __half2float(k_base[off + 96]);
            v0 = __half2float(v_base[off +  0]);
            v1 = __half2float(v_base[off + 32]);
            v2 = __half2float(v_base[off + 64]);
            v3 = __half2float(v_base[off + 96]);
        } else {
            const int src_c     = kv_pos - pos0;
            const size_t kv_off = ((size_t)src_c * n_head_kv + kv_h) * HD + lane;
            k0 = __half2float(__float2half(k[kv_off +  0]));
            k1 = __half2float(__float2half(k[kv_off + 32]));
            k2 = __half2float(__float2half(k[kv_off + 64]));
            k3 = __half2float(__float2half(k[kv_off + 96]));
            v0 = __half2float(__float2half(v[kv_off +  0]));
            v1 = __half2float(__float2half(v[kv_off + 32]));
            v2 = __half2float(__float2half(v[kv_off + 64]));
            v3 = __half2float(__float2half(v[kv_off + 96]));
        }

        float kq_dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        kq_dot = warp_reduce_sum_f(kq_dot);

        const int dist = pos - kv_pos;
        float rb = 0.0f;
        if (dist < n_extent && lane < n_rel) {
            rb = rel_bias[(size_t)dist * n_rel + lane] * r_lane;
        }
        rb = warp_reduce_sum_f(rb);

        const float score  = kq_dot * inv_sqrt_d + rb - sink_h;
        const float m_next = fmaxf(m_w, score);
        const float alpha  = (l_w > 0.0f) ? expf(m_w - m_next) : 0.0f;
        const float beta   = expf(score - m_next);

        l_w = fmaf(l_w, alpha, beta);
        o0  = fmaf(o0, alpha, __fmul_rn(beta, v0));
        o1  = fmaf(o1, alpha, __fmul_rn(beta, v1));
        o2  = fmaf(o2, alpha, __fmul_rn(beta, v2));
        o3  = fmaf(o3, alpha, __fmul_rn(beta, v3));
        m_w = m_next;
    }

    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_o[NW][HD];

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_o[warp][lane +  0] = o0;
    s_o[warp][lane + 32] = o1;
    s_o[warp][lane + 64] = o2;
    s_o[warp][lane + 96] = o3;
    __syncthreads();

    if (tid < HD) {
        float m_glob = s_m[0];
        for (int w = 1; w < NW; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > m_glob) {
                m_glob = s_m[w];
            }
        }
        float l_glob = 0.0f;
        float o_glob = 0.0f;
        for (int w = 0; w < NW; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = expf(s_m[w] - m_glob);
                l_glob += s_l[w] * sc;
                o_glob += s_o[w][tid] * sc;
            }
        }
        const float out_val = o_glob / l_glob;
        const size_t idx    = ((size_t)c * n_head + h) * HD + tid;
        const float g_val   = 1.0f / (1.0f + expf(-gate[idx]));
        out[idx] = out_val * g_val;
    }
}

template <int NCOLS>
static void launch_attn_decode_f16_ncols(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        const __half *d_k_cache,
        const __half *d_v_cache,
        float       *d_out,
        int          n_head,
        int          n_kv,
        int          n_rel,
        int          n_extent,
        int          kv_cap,
        int          pos0) {
    inkling2_attn_decode_f16_ncols_kernel<NCOLS><<<n_head, 256, 0, g_stream>>>(
        d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
        d_k_cache, d_v_cache, d_out,
        n_head, n_kv, n_rel, n_extent, kv_cap, pos0);
    CUDA_CHECK_LAST();
}

void inkling2_attn_f32_ncols(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        void        *d_k_cache,
        void        *d_v_cache,
        float       *d_out,
        int          n_head,
        int          n_kv,
        int          head_dim,
        int          n_rel,
        int          n_extent,
        int          kv_cap,
        int          is_swa,
        int          pos0,
        int          ncols) {
    if (ncols <= 0) return;
    if (head_dim != 128 || n_rel > 32) {
        fprintf(stderr, "[INKLING2 GPU] attn_f32_ncols: unsupported head_dim=%d or n_rel=%d\n", head_dim, n_rel);
        abort();
    }
    const float *q = d_q;
    const float *k = d_k;
    const float *v = d_v;
    const float *r = d_r;
    const float *sinks = d_sinks;
    const float *gate = d_gate;
    float *out = d_out;
    int cur_pos = pos0;
    int rem = ncols;

    while (rem > 0) {
        int step = (rem > INKLING2_MAX_NCOLS) ? INKLING2_MAX_NCOLS : rem;
        if (step == 1) {
            inkling2_attn_f32(
                q, k, v, r, d_rel_bias, sinks, gate,
                d_k_cache, d_v_cache, out,
                n_head, n_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, cur_pos);
        } else {
            // Decode BEFORE writing K/V so SWA ring wraparound never clobbers an earlier column's window.
            if (is_swa && cur_pos + step - 1 >= kv_cap) {
                dim3 grid_dec((unsigned)n_head, (unsigned)step, 1);
                inkling2_attn_decode_f16_swa_wrap_ncols_kernel<<<grid_dec, 256, 0, g_stream>>>(
                    q, k, v, r, d_rel_bias, sinks, gate,
                    (const __half *)d_k_cache, (const __half *)d_v_cache, out,
                    n_head, n_kv, n_rel, n_extent, kv_cap, cur_pos);
                CUDA_CHECK_LAST();
            } else {
                switch (step) {
                    case 2: launch_attn_decode_f16_ncols<2>(q, k, v, r, d_rel_bias, sinks, gate, (const __half *)d_k_cache, (const __half *)d_v_cache, out, n_head, n_kv, n_rel, n_extent, kv_cap, cur_pos); break;
                    case 3: launch_attn_decode_f16_ncols<3>(q, k, v, r, d_rel_bias, sinks, gate, (const __half *)d_k_cache, (const __half *)d_v_cache, out, n_head, n_kv, n_rel, n_extent, kv_cap, cur_pos); break;
                    case 4: launch_attn_decode_f16_ncols<4>(q, k, v, r, d_rel_bias, sinks, gate, (const __half *)d_k_cache, (const __half *)d_v_cache, out, n_head, n_kv, n_rel, n_extent, kv_cap, cur_pos); break;
                    case 5: launch_attn_decode_f16_ncols<5>(q, k, v, r, d_rel_bias, sinks, gate, (const __half *)d_k_cache, (const __half *)d_v_cache, out, n_head, n_kv, n_rel, n_extent, kv_cap, cur_pos); break;
                    case 6: launch_attn_decode_f16_ncols<6>(q, k, v, r, d_rel_bias, sinks, gate, (const __half *)d_k_cache, (const __half *)d_v_cache, out, n_head, n_kv, n_rel, n_extent, kv_cap, cur_pos); break;
                    case 7: launch_attn_decode_f16_ncols<7>(q, k, v, r, d_rel_bias, sinks, gate, (const __half *)d_k_cache, (const __half *)d_v_cache, out, n_head, n_kv, n_rel, n_extent, kv_cap, cur_pos); break;
                    case 8: launch_attn_decode_f16_ncols<8>(q, k, v, r, d_rel_bias, sinks, gate, (const __half *)d_k_cache, (const __half *)d_v_cache, out, n_head, n_kv, n_rel, n_extent, kv_cap, cur_pos); break;
                }
            }
            dim3 grid_kv((unsigned)n_kv, (unsigned)step, 1);
            inkling2_kv_write_f16_ncols_kernel<<<grid_kv, head_dim, 0, g_stream>>>(
                k, v, (__half *)d_k_cache, (__half *)d_v_cache,
                n_kv, head_dim, kv_cap, is_swa, cur_pos, step);
            CUDA_CHECK_LAST();
        }
        q     += (size_t)step * n_head * head_dim;
        k     += (size_t)step * n_kv * head_dim;
        v     += (size_t)step * n_kv * head_dim;
        r     += (size_t)step * n_head * n_rel;
        sinks += (size_t)step * n_head;
        gate  += (size_t)step * n_head * head_dim;
        out   += (size_t)step * n_head * head_dim;
        cur_pos += step;
        rem     -= step;
    }
}

__global__ void inkling2_kv_write_f16_ncols_dev_kernel(
        const float * __restrict__ k,
        const float * __restrict__ v,
        __half * __restrict__ k_cache,
        __half * __restrict__ v_cache,
        int n_head_kv,
        int head_dim,
        int kv_cap,
        int is_swa,
        const int * __restrict__ d_pos0,
        int ncols) {
    const int kv_h = blockIdx.x;
    const int c    = blockIdx.y;
    const int d    = threadIdx.x;
    if (kv_h >= n_head_kv || c >= ncols || d >= head_dim) return;
    if (is_swa && c < ncols - kv_cap) return;

    const int pos0      = *d_pos0;
    const int pos       = pos0 + c;
    const int write_idx = is_swa ? (pos % kv_cap) : pos;

    const size_t src_idx = ((size_t)c * n_head_kv + kv_h) * head_dim + d;
    const size_t dst_idx = ((size_t)kv_h * kv_cap + (size_t)write_idx) * head_dim + d;
    k_cache[dst_idx] = __float2half(k[src_idx]);
    v_cache[dst_idx] = __float2half(v[src_idx]);
}

template <int NCOLS>
__global__ void inkling2_attn_decode_f16_ncols_dev_kernel(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ r,
        const float * __restrict__ rel_bias,
        const float * __restrict__ sinks,
        const float * __restrict__ gate,
        const __half * __restrict__ k_cache,
        const __half * __restrict__ v_cache,
        float * __restrict__ out,
        int n_head,
        int n_head_kv,
        int n_rel,
        int n_extent,
        int kv_cap,
        int is_swa,
        const int * __restrict__ d_pos0) {
    constexpr int HD = 128;
    constexpr int NW = 8;
    const int h = blockIdx.x;
    if (h >= n_head) return;

    const int pos0 = *d_pos0;
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    const int kv_h = h / (n_head / n_head_kv);
    const float inv_sqrt_d = 1.0f / sqrtf((float)HD);

    __shared__ float s_R[NCOLS][32];
    __shared__ float s_q[NCOLS][HD];
    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_o[NW][HD];

    for (int idx = tid; idx < NCOLS * HD; idx += 256) {
        const int c = idx / HD;
        const int d = idx % HD;
        s_q[c][d] = q[((size_t)c * n_head + h) * HD + d];
    }
    for (int idx = tid; idx < NCOLS * n_rel; idx += 256) {
        const int c = idx / n_rel;
        const int d = idx % n_rel;
        s_R[c][d] = r[((size_t)c * n_head + h) * n_rel + d];
    }
    __syncthreads();

    const __half *k_base = k_cache + (size_t)kv_h * kv_cap * HD;
    const __half *v_base = v_cache + (size_t)kv_h * kv_cap * HD;

    float m_w[NCOLS], l_w[NCOLS];
    float o0[NCOLS], o1[NCOLS], o2[NCOLS], o3[NCOLS];
    float sink_h[NCOLS], r_lane[NCOLS];

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        m_w[c]    = (warp == 0) ? 0.0f : -INFINITY;
        l_w[c]    = (warp == 0) ? 1.0f : 0.0f;
        o0[c]     = 0.0f;
        o1[c]     = 0.0f;
        o2[c]     = 0.0f;
        o3[c]     = 0.0f;
        sink_h[c] = sinks[(size_t)c * n_head + h];
        r_lane[c] = (lane < n_rel) ? s_R[c][lane] : 0.0f;
    }

    const int min_start  = (is_swa && pos0 >= kv_cap) ? (pos0 - kv_cap + 1) : 0;
    const int max_kv_len = (pos0 + NCOLS) - min_start;
    for (int step = warp; step < max_kv_len; step += NW) {
        const int kv_pos = min_start + step;
        float k0, k1, k2, k3;
        float v0, v1, v2, v3;
        if (kv_pos < pos0) {
            const int read_idx = is_swa ? (kv_pos % kv_cap) : kv_pos;
            const size_t off   = (size_t)read_idx * HD + lane;
            k0 = __half2float(k_base[off +  0]);
            k1 = __half2float(k_base[off + 32]);
            k2 = __half2float(k_base[off + 64]);
            k3 = __half2float(k_base[off + 96]);
            v0 = __half2float(v_base[off +  0]);
            v1 = __half2float(v_base[off + 32]);
            v2 = __half2float(v_base[off + 64]);
            v3 = __half2float(v_base[off + 96]);
        } else {
            const int src_c     = kv_pos - pos0;
            const size_t kv_off = ((size_t)src_c * n_head_kv + kv_h) * HD + lane;
            k0 = __half2float(__float2half(k[kv_off +  0]));
            k1 = __half2float(__float2half(k[kv_off + 32]));
            k2 = __half2float(__float2half(k[kv_off + 64]));
            k3 = __half2float(__float2half(k[kv_off + 96]));
            v0 = __half2float(__float2half(v[kv_off +  0]));
            v1 = __half2float(__float2half(v[kv_off + 32]));
            v2 = __half2float(__float2half(v[kv_off + 64]));
            v3 = __half2float(__float2half(v[kv_off + 96]));
        }

#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const int pos_c   = pos0 + c;
            const int start_c = (is_swa && pos_c >= kv_cap) ? (pos_c - kv_cap + 1) : 0;
            if (kv_pos >= start_c && kv_pos <= pos_c) {
                float kq_dot = s_q[c][lane +  0] * k0
                             + s_q[c][lane + 32] * k1
                             + s_q[c][lane + 64] * k2
                             + s_q[c][lane + 96] * k3;
                kq_dot = warp_reduce_sum_f(kq_dot);

                const int dist = pos_c - kv_pos;
                float rb = 0.0f;
                if (dist < n_extent && lane < n_rel) {
                    rb = rel_bias[(size_t)dist * n_rel + lane] * r_lane[c];
                }
                rb = warp_reduce_sum_f(rb);

                const float score  = kq_dot * inv_sqrt_d + rb - sink_h[c];
                const float m_next = fmaxf(m_w[c], score);
                const float alpha  = (l_w[c] > 0.0f) ? expf(m_w[c] - m_next) : 0.0f;
                const float beta   = expf(score - m_next);

                l_w[c] = fmaf(l_w[c], alpha, beta);
                o0[c]  = fmaf(o0[c], alpha, __fmul_rn(beta, v0));
                o1[c]  = fmaf(o1[c], alpha, __fmul_rn(beta, v1));
                o2[c]  = fmaf(o2[c], alpha, __fmul_rn(beta, v2));
                o3[c]  = fmaf(o3[c], alpha, __fmul_rn(beta, v3));
                m_w[c] = m_next;
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (lane == 0) {
            s_m[warp] = m_w[c];
            s_l[warp] = l_w[c];
        }
        s_o[warp][lane +  0] = o0[c];
        s_o[warp][lane + 32] = o1[c];
        s_o[warp][lane + 64] = o2[c];
        s_o[warp][lane + 96] = o3[c];
        __syncthreads();

        if (tid < HD) {
            float m_glob = s_m[0];
            for (int w = 1; w < NW; ++w) {
                if (s_l[w] > 0.0f && s_m[w] > m_glob) {
                    m_glob = s_m[w];
                }
            }
            float l_glob = 0.0f;
            float o_glob = 0.0f;
            for (int w = 0; w < NW; ++w) {
                if (s_l[w] > 0.0f) {
                    const float sc = expf(s_m[w] - m_glob);
                    l_glob += s_l[w] * sc;
                    o_glob += s_o[w][tid] * sc;
                }
            }
            const float out_val = o_glob / l_glob;
            const size_t idx    = ((size_t)c * n_head + h) * HD + tid;
            const float g_val   = 1.0f / (1.0f + expf(-gate[idx]));
            out[idx] = out_val * g_val;
        }
        __syncthreads();
    }
}

template <int NCOLS>
static void launch_attn_decode_f16_ncols_dev(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        const __half *d_k_cache,
        const __half *d_v_cache,
        float       *d_out,
        int          n_head,
        int          n_kv,
        int          n_rel,
        int          n_extent,
        int          kv_cap,
        int          is_swa,
        const int   *d_pos0) {
    inkling2_attn_decode_f16_ncols_dev_kernel<NCOLS><<<n_head, 256, 0, g_stream>>>(
        d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
        d_k_cache, d_v_cache, d_out,
        n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0);
    CUDA_CHECK_LAST();
}

void inkling2_attn_f32_ncols_dev(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        void        *d_k_cache,
        void        *d_v_cache,
        float       *d_out,
        int          n_head,
        int          n_kv,
        int          head_dim,
        int          n_rel,
        int          n_extent,
        int          kv_cap,
        int          is_swa,
        const int   *d_pos0,
        int          ncols) {
    if (ncols <= 0) return;
    if (head_dim != 128 || n_rel > 32 || ncols > INKLING2_MAX_NCOLS) {
        fprintf(stderr, "[INKLING2 GPU] attn_f32_ncols_dev: unsupported head_dim=%d n_rel=%d ncols=%d\n",
                head_dim, n_rel, ncols);
        abort();
    }
    if (ncols == 1) {
        inkling2_attn_f32_dev(
            d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
            d_k_cache, d_v_cache, d_out,
            n_head, n_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, d_pos0);
        return;
    }
    // Decode BEFORE writing K/V so SWA ring wraparound never clobbers an earlier column's window.
    switch (ncols) {
        case 2: launch_attn_decode_f16_ncols_dev<2>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
        case 3: launch_attn_decode_f16_ncols_dev<3>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
        case 4: launch_attn_decode_f16_ncols_dev<4>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
        case 5: launch_attn_decode_f16_ncols_dev<5>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
        case 6: launch_attn_decode_f16_ncols_dev<6>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
        case 7: launch_attn_decode_f16_ncols_dev<7>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
        case 8: launch_attn_decode_f16_ncols_dev<8>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
    }
    dim3 grid_kv((unsigned)n_kv, (unsigned)ncols, 1);
    inkling2_kv_write_f16_ncols_dev_kernel<<<grid_kv, head_dim, 0, g_stream>>>(
        d_k, d_v, (__half *)d_k_cache, (__half *)d_v_cache,
        n_kv, head_dim, kv_cap, is_swa, d_pos0, ncols);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// 8. Batched MoE Router: router_top8_f32_ncols
// -----------------------------------------------------------------------------
template <int NE, int TOPK, int NCOLS>
__global__ void inkling2_router_topk_ncols_kernel(
        const float * __restrict__ x,
        const float * __restrict__ gate_inp,
        const float * __restrict__ bias,
        int * __restrict__ ids_out,
        float * __restrict__ w_out,
        int n_embd,
        float expert_weights_scale) {
    constexpr int NC = NE / 32;
    __shared__ float s_logit[NCOLS][NE];
    const int warp = threadIdx.x >> 5; // 0..31
    const int lane = threadIdx.x & 31;

#pragma unroll
    for (int r = 0; r < NC; ++r) {
        const int e = warp + 32 * r;
        const float *wrow = gate_inp + (size_t)e * n_embd;
        float acc[NCOLS];
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

        for (int i = lane; i < n_embd; i += 32) {
            const float wv = wrow[i];
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                acc[c] = fmaf(wv, x[(size_t)c * n_embd + i], acc[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const float s = warp_reduce_sum_f(acc[c]);
            if (lane == 0) s_logit[c][e] = s;
        }
    }
    __syncthreads();

    if (warp >= NCOLS) return;
    const int col = warp;

    float p[NC], sel[NC];
#pragma unroll
    for (int r = 0; r < NC; ++r) {
        const int e = lane + 32 * r;
        const float logit = s_logit[col][e];
        p[r]   = 1.0f / (1.0f + expf(-logit));
        sel[r] = p[r] + (bias ? bias[e] : 0.0f);
    }

    int   my_id = -1;
    float my_p  = 0.0f;
    float psum  = 0.0f;

#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float bv = sel[0];
        int   bi = lane;
#pragma unroll
        for (int r = 1; r < NC; ++r) {
            if (sel[r] > bv) {
                bv = sel[r];
                bi = lane + 32 * r;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, mask, 32);
            int   oi = __shfl_xor_sync(0xffffffff, bi, mask, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float wp = __shfl_sync(0xffffffff, p[0], bi & 31, 32);
#pragma unroll
        for (int r = 1; r < NC; ++r) {
            const float wc = __shfl_sync(0xffffffff, p[r], bi & 31, 32);
            if ((bi >> 5) == r) wp = wc;
        }
        if (lane == k) {
            my_id = bi;
            my_p  = wp;
        }
        psum += wp;
#pragma unroll
        for (int r = 0; r < NC; ++r) {
            if (bi == lane + 32 * r) sel[r] = -INFINITY;
        }
    }

    const float inv_denom = expert_weights_scale / (psum + 1e-20f);
    if (lane < TOPK) {
        ids_out[(size_t)col * TOPK + lane] = my_id;
        w_out[(size_t)col * TOPK + lane]   = my_p * inv_denom;
    }
}

template <int NE, int TOPK, int NCOLS>
static void launch_router_topk_ncols(
        const float *d_cur,
        const float *d_gate_inp,
        const float *d_exp_probs_b,
        int         *d_ids_out,
        float       *d_w_out,
        int          n_embd,
        float        expert_weights_scale) {
    inkling2_router_topk_ncols_kernel<NE, TOPK, NCOLS><<<1, 1024, 0, g_stream>>>(
        d_cur, d_gate_inp, d_exp_probs_b, d_ids_out, d_w_out, n_embd, expert_weights_scale);
    CUDA_CHECK_LAST();
}

void inkling2_router_top8_f32_ncols(
        const float *d_cur,
        const float *d_gate_inp,
        const float *d_exp_probs_b,
        int         *d_ids_out,
        float       *d_w_out,
        int          n_embd,
        int          n_expert,
        int          top_k,
        float        expert_weights_scale,
        int          ncols) {
    if (ncols <= 0) return;
    if (top_k != 8 || (n_expert != 128 && n_expert != 64)) {
        fprintf(stderr, "[INKLING2 GPU] router_top8_ncols: unsupported n_expert=%d top_k=%d\n", n_expert, top_k);
        abort();
    }
    const float *cur = d_cur;
    int *ids = d_ids_out;
    float *w = d_w_out;
    int rem = ncols;
    while (rem > 0) {
        int step = (rem > INKLING2_MAX_NCOLS) ? INKLING2_MAX_NCOLS : rem;
        if (step == 1) {
            inkling2_router_top8_f32(
                cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, n_expert, top_k, expert_weights_scale);
        } else if (n_expert == 128) {
            switch (step) {
                case 2: launch_router_topk_ncols<128, 8, 2>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 3: launch_router_topk_ncols<128, 8, 3>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 4: launch_router_topk_ncols<128, 8, 4>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 5: launch_router_topk_ncols<128, 8, 5>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 6: launch_router_topk_ncols<128, 8, 6>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 7: launch_router_topk_ncols<128, 8, 7>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 8: launch_router_topk_ncols<128, 8, 8>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
            }
        } else {
            switch (step) {
                case 2: launch_router_topk_ncols<64, 8, 2>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 3: launch_router_topk_ncols<64, 8, 3>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 4: launch_router_topk_ncols<64, 8, 4>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 5: launch_router_topk_ncols<64, 8, 5>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 6: launch_router_topk_ncols<64, 8, 6>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 7: launch_router_topk_ncols<64, 8, 7>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
                case 8: launch_router_topk_ncols<64, 8, 8>(cur, d_gate_inp, d_exp_probs_b, ids, w, n_embd, expert_weights_scale); break;
            }
        }
        cur += (size_t)step * n_embd;
        ids += (size_t)step * top_k;
        w   += (size_t)step * top_k;
        rem -= step;
    }
}

// -----------------------------------------------------------------------------
// 9. Deduplicated union-of-hits MoE eval: hit_experts_eval_q8_1_ncols
// -----------------------------------------------------------------------------
struct nvfp4_decoded_kqs_t {
    int2  v0[2];
    int2  v1[2];
    float dw[2];
};

static __device__ __forceinline__ nvfp4_decoded_kqs_t load_nvfp4_kqs(
        const inkling2_block_nvfp4 * __restrict__ bq4, int kqs) {
    nvfp4_decoded_kqs_t out;
#pragma unroll
    for (int i = 0; i < INKLING2_VDR_NVFP4_Q8_1 / 2; ++i) {
        const int iqs0 = kqs + 2 * i;
        const int iqs1 = iqs0 + 1;
        const int is   = iqs0 >> 1;
        out.v0[i] = get_int_from_table_16_fp4(get_int_b4_c(bq4->qs, iqs0));
        out.v1[i] = get_int_from_table_16_fp4(get_int_b4_c(bq4->qs, iqs1));
        out.dw[i] = ue4m3_to_fp32_dev(bq4->d[is]);
    }
    return out;
}

static __device__ __forceinline__ float dot_nvfp4_decoded_q8_1(
        const nvfp4_decoded_kqs_t &w,
        const inkling2_block_q8_1 * __restrict__ bq8_1,
        int kqs) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < INKLING2_VDR_NVFP4_Q8_1 / 2; ++i) {
        const int is = (kqs + 2 * i) >> 1;
        const inkling2_block_q8_1 *bq8 = bq8_1 + (is >> 1);
        const int i8 = (is & 1) << 2;

        int sumi = __dp4a(w.v0[i].x, get_int_b4_c(bq8->qs, i8 + 0), 0);
        sumi     = __dp4a(w.v0[i].y, get_int_b4_c(bq8->qs, i8 + 2), sumi);
        sumi     = __dp4a(w.v1[i].x, get_int_b4_c(bq8->qs, i8 + 1), sumi);
        sumi     = __dp4a(w.v1[i].y, get_int_b4_c(bq8->qs, i8 + 3), sumi);

        const float d = w.dw[i] * __low2float(bq8->ds);
        sum += d * (float)sumi;
    }
    return sum;
}

struct inkling2_hit_gu_ncols_args_t {
    const void *d_gu[INKLING2_MAX_UNIQUE_HITS];
    float       scale_gu[INKLING2_MAX_UNIQUE_HITS];
    uint32_t    col_mask[INKLING2_MAX_UNIQUE_HITS];
    uint16_t    pair_base[INKLING2_MAX_UNIQUE_HITS];
    int         n_unique_hits;
};

struct inkling2_hit_dn_ncols_args_t {
    const void *d_down[INKLING2_MAX_UNIQUE_HITS];
    float       scale_down_w[INKLING2_MAX_UNIQUE_HITS][INKLING2_MAX_NCOLS];
    uint32_t    col_mask[INKLING2_MAX_UNIQUE_HITS];
    uint16_t    pair_base[INKLING2_MAX_UNIQUE_HITS];
    int         n_unique_hits;
};

template <int ROWS_PER_BLOCK, bool IS_NVFP4, int NCOLS>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_hit_gate_up_situ_q8_1_ncols_kernel(
        inkling2_hit_gu_ncols_args_t args,
        const inkling2_block_q8_1 * __restrict__ xq8,
        float * __restrict__ act_out,
        int n_embd,
        int ffn_dim,
        float situ_beta,
        float situ_linear_beta) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= ffn_dim) return;
    const int u = blockIdx.y;
    const uint32_t mask = args.col_mask[u];
    if (!mask) return;

    const int lane = threadIdx.x;
    const float sc = args.scale_gu[u];
    const int nblk_q8 = n_embd / INKLING2_QK8_1;

    float g_dot[NCOLS], u_dot[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        g_dot[c] = 0.0f;
        u_dot[c] = 0.0f;
    }

    if (IS_NVFP4) {
        const int nblk = n_embd / QK_NVFP4;
        const inkling2_block_nvfp4 *base = (const inkling2_block_nvfp4 *)args.d_gu[u];
        const inkling2_block_nvfp4 *rg   = base + (size_t)row * nblk;
        const inkling2_block_nvfp4 *ru   = base + (size_t)(ffn_dim + row) * nblk;
        constexpr int vdr = INKLING2_VDR_NVFP4_Q8_1;
        constexpr int tpsb = INKLING2_QI_NVFP4 / vdr;
        constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI_NVFP4;
        const int kqs = vdr * (lane % tpsb);

        for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
            const nvfp4_decoded_kqs_t wg = load_nvfp4_kqs(rg + kbx, kqs);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (mask & (1u << c)) {
                    const inkling2_block_q8_1 *xk = xq8 + (size_t)c * nblk_q8 + kbx * 2;
                    g_dot[c] += dot_nvfp4_decoded_q8_1(wg, xk, kqs);
                }
            }
            const nvfp4_decoded_kqs_t wu = load_nvfp4_kqs(ru + kbx, kqs);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (mask & (1u << c)) {
                    const inkling2_block_q8_1 *xk = xq8 + (size_t)c * nblk_q8 + kbx * 2;
                    u_dot[c] += dot_nvfp4_decoded_q8_1(wu, xk, kqs);
                }
            }
        }
    } else {
        const int nblk = n_embd / QK8_0;
        const block_q8_0 *base = (const block_q8_0 *)args.d_gu[u];
        const block_q8_0 *rg   = base + (size_t)row * nblk;
        const block_q8_0 *ru   = base + (size_t)(ffn_dim + row) * nblk;
        constexpr int vdr = INKLING2_VDR_Q8_0_Q8_1;
        constexpr int tpsb = INKLING2_QI8_0 / vdr;
        constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI8_0;
        const int kqs = vdr * (lane % tpsb);

        for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
            const q8_0_decoded_kqs_t wg = load_q8_0_kqs(rg + kbx, kqs);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (mask & (1u << c)) {
                    const inkling2_block_q8_1 *xk = xq8 + (size_t)c * nblk_q8 + kbx;
                    g_dot[c] += dot_q8_0_decoded_q8_1(wg, xk, kqs);
                }
            }
            const q8_0_decoded_kqs_t wu = load_q8_0_kqs(ru + kbx, kqs);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (mask & (1u << c)) {
                    const inkling2_block_q8_1 *xk = xq8 + (size_t)c * nblk_q8 + kbx;
                    u_dot[c] += dot_q8_0_decoded_q8_1(wu, xk, kqs);
                }
            }
        }
    }

    const int pbase = args.pair_base[u];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (mask & (1u << c)) {
            const float gs = warp_reduce_sum_f(g_dot[c]);
            const float us = warp_reduce_sum_f(u_dot[c]);
            if (lane == 0) {
                const int slot = pbase + __popc(mask & ((1u << c) - 1u));
                act_out[(size_t)slot * ffn_dim + row] = situ_act(
                    gs * sc, us * sc, situ_beta, situ_linear_beta);
            }
        }
    }
}

template <int ROWS_PER_BLOCK, bool IS_NVFP4, int NCOLS>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_hit_down_sum_q8_1_ncols_kernel(
        inkling2_hit_dn_ncols_args_t args,
        const inkling2_block_q8_1 * __restrict__ act_q8,
        float * __restrict__ out,
        int ffn_dim,
        int n_embd) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= n_embd) return;
    const int lane = threadIdx.x;
    const int nblk_q8 = ffn_dim / INKLING2_QK8_1;

    float total[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) total[c] = 0.0f;

    for (int u = 0; u < args.n_unique_hits; ++u) {
        const uint32_t mask = args.col_mask[u];
        if (!mask) continue;
        const int pbase = args.pair_base[u];

        float dot[NCOLS];
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) dot[c] = 0.0f;

        if (IS_NVFP4) {
            const int nblk = ffn_dim / QK_NVFP4;
            const inkling2_block_nvfp4 *rw = (const inkling2_block_nvfp4 *)args.d_down[u] + (size_t)row * nblk;
            constexpr int vdr = INKLING2_VDR_NVFP4_Q8_1;
            constexpr int tpsb = INKLING2_QI_NVFP4 / vdr;
            constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI_NVFP4;
            const int kqs = vdr * (lane % tpsb);

            for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
                const nvfp4_decoded_kqs_t bw = load_nvfp4_kqs(rw + kbx, kqs);
#pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                    if (mask & (1u << c)) {
                        const int slot = pbase + __popc(mask & ((1u << c) - 1u));
                        const inkling2_block_q8_1 *ak = act_q8 + (size_t)slot * nblk_q8 + kbx * 2;
                        dot[c] += dot_nvfp4_decoded_q8_1(bw, ak, kqs);
                    }
                }
            }
        } else {
            const int nblk = ffn_dim / QK8_0;
            const block_q8_0 *rw = (const block_q8_0 *)args.d_down[u] + (size_t)row * nblk;
            constexpr int vdr = INKLING2_VDR_Q8_0_Q8_1;
            constexpr int tpsb = INKLING2_QI8_0 / vdr;
            constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI8_0;
            const int kqs = vdr * (lane % tpsb);

            for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
                const q8_0_decoded_kqs_t bw = load_q8_0_kqs(rw + kbx, kqs);
#pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                    if (mask & (1u << c)) {
                        const int slot = pbase + __popc(mask & ((1u << c) - 1u));
                        const inkling2_block_q8_1 *ak = act_q8 + (size_t)slot * nblk_q8 + kbx;
                        dot[c] += dot_q8_0_decoded_q8_1(bw, ak, kqs);
                    }
                }
            }
        }

#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (mask & (1u << c)) {
                const float dc = warp_reduce_sum_f(dot[c]);
                if (lane == 0) {
                    total[c] += dc * args.scale_down_w[u][c];
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            out[(size_t)c * n_embd + row] = total[c];
        }
    }
}

template <bool IS_NVFP4, int NCOLS>
static void launch_hit_experts_eval_q8_1_ncols(
        const inkling2_hit_gu_ncols_args_t &gu_args,
        const inkling2_hit_dn_ncols_args_t &dn_args,
        const inkling2_block_q8_1 *d_xq8,
        float       *d_act_scratch,
        void        *d_act_q8_scratch,
        float       *d_out,
        int          n_unique_hits,
        int          n_active_pairs,
        int          n_embd,
        int          ffn_dim,
        float        situ_beta,
        float        situ_linear_beta) {
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid_gu((unsigned)((ffn_dim + RPB - 1) / RPB), (unsigned)n_unique_hits, 1);
    dim3 grid_dn((unsigned)((n_embd  + RPB - 1) / RPB), 1, 1);

    inkling2_hit_gate_up_situ_q8_1_ncols_kernel<RPB, IS_NVFP4, NCOLS><<<grid_gu, block, 0, g_stream>>>(
        gu_args, d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
    CUDA_CHECK_LAST();

    inkling2_quantize_q8_1(d_act_scratch, d_act_q8_scratch, n_active_pairs * ffn_dim);

    inkling2_hit_down_sum_q8_1_ncols_kernel<RPB, IS_NVFP4, NCOLS><<<grid_dn, block, 0, g_stream>>>(
        dn_args, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_out, ffn_dim, n_embd);
    CUDA_CHECK_LAST();
}

void inkling2_hit_experts_eval_q8_1_ncols(
        int                exps_type,
        const float       *d_x,
        const void        *d_xq8,
        int                n_unique_hits,
        const void *const *h_d_gu,
        const void *const *h_d_down,
        const float       *h_scale_gu,
        const float       *h_scale_down,
        const uint32_t    *h_col_mask,
        const float       *h_col_w,
        float             *d_act_scratch,
        void              *d_act_q8_scratch,
        float             *d_out,
        int                n_embd,
        int                ffn_dim,
        float              situ_beta,
        float              situ_linear_beta,
        int                ncols) {
    if (ncols <= 0 || n_embd <= 0) return;
    if (n_unique_hits <= 0) {
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, (size_t)ncols * n_embd * sizeof(float), g_stream));
        return;
    }
    if (ncols > INKLING2_MAX_NCOLS) {
        fprintf(stderr, "[INKLING2 GPU] hit_experts_eval_q8_1_ncols: ncols=%d exceeds max %d\n",
                ncols, INKLING2_MAX_NCOLS);
        abort();
    }
    if (n_unique_hits > INKLING2_MAX_UNIQUE_HITS) {
        fprintf(stderr, "[INKLING2 GPU] hit_experts_eval_q8_1_ncols: n_unique_hits=%d exceeds max %d\n",
                n_unique_hits, INKLING2_MAX_UNIQUE_HITS);
        abort();
    }

    // F32 fallback (also used when d_xq8 == NULL, e.g. exact verification mode).
    if (!d_xq8) {
        const void *c_gu[INKLING2_MAX_UNIQUE_HITS];
        const void *c_dn[INKLING2_MAX_UNIQUE_HITS];
        float       c_sgu[INKLING2_MAX_UNIQUE_HITS];
        float       c_sdn[INKLING2_MAX_UNIQUE_HITS];
        float       c_w[INKLING2_MAX_UNIQUE_HITS];
        for (int c = 0; c < ncols; ++c) {
            int n_col_hits = 0;
            const uint32_t bit = 1u << c;
            for (int u = 0; u < n_unique_hits; ++u) {
                if (h_col_mask[u] & bit) {
                    c_gu[n_col_hits]  = h_d_gu[u];
                    c_dn[n_col_hits]  = h_d_down[u];
                    c_sgu[n_col_hits] = h_scale_gu ? h_scale_gu[u] : 1.0f;
                    c_sdn[n_col_hits] = h_scale_down ? h_scale_down[u] : 1.0f;
                    c_w[n_col_hits]   = h_col_w[(size_t)c * n_unique_hits + u];
                    ++n_col_hits;
                }
            }
            inkling2_hit_experts_eval(
                exps_type, d_x + (size_t)c * n_embd, n_col_hits,
                c_gu, c_dn, c_sgu, c_sdn, c_w,
                d_act_scratch, d_out + (size_t)c * n_embd,
                n_embd, ffn_dim, situ_beta, situ_linear_beta);
        }
        return;
    }

    if (exps_type == INKLING2_GGML_TYPE_NVFP4) {
        if (n_embd % 64 != 0 || ffn_dim % 64 != 0) {
            fprintf(stderr, "[INKLING2 GPU] hit_experts_eval_q8_1_ncols NVFP4: dims (%d, %d) must be multiples of 64\n",
                    n_embd, ffn_dim);
            abort();
        }
    } else if (exps_type == (int)GGML_TYPE_Q8_0) {
        if (n_embd % QK8_0 != 0 || ffn_dim % QK8_0 != 0) {
            fprintf(stderr, "[INKLING2 GPU] hit_experts_eval_q8_1_ncols Q8_0: dims (%d, %d) must be multiples of 32\n",
                    n_embd, ffn_dim);
            abort();
        }
    } else {
        fprintf(stderr, "[INKLING2 GPU] hit_experts_eval_q8_1_ncols: unsupported exps_type=%d\n", exps_type);
        abort();
    }

    if (ncols == 1 && n_unique_hits <= INKLING2_MAX_HITS) {
        const void *c_gu[INKLING2_MAX_HITS];
        const void *c_dn[INKLING2_MAX_HITS];
        float       c_sgu[INKLING2_MAX_HITS];
        float       c_sdn[INKLING2_MAX_HITS];
        float       c_w[INKLING2_MAX_HITS];
        int n_col_hits = 0;
        for (int u = 0; u < n_unique_hits; ++u) {
            if (h_col_mask[u] & 1u) {
                c_gu[n_col_hits]  = h_d_gu[u];
                c_dn[n_col_hits]  = h_d_down[u];
                c_sgu[n_col_hits] = h_scale_gu ? h_scale_gu[u] : 1.0f;
                c_sdn[n_col_hits] = h_scale_down ? h_scale_down[u] : 1.0f;
                c_w[n_col_hits]   = h_col_w[u];
                ++n_col_hits;
            }
        }
        inkling2_hit_experts_eval_q8_1(
            exps_type, d_x, d_xq8, n_col_hits,
            c_gu, c_dn, c_sgu, c_sdn, c_w,
            d_act_scratch, d_act_q8_scratch, d_out,
            n_embd, ffn_dim, situ_beta, situ_linear_beta);
        return;
    }

    const uint32_t col_valid_mask = (ncols == 32) ? 0xffffffffu : ((1u << ncols) - 1u);
    inkling2_hit_gu_ncols_args_t gu_args;
    inkling2_hit_dn_ncols_args_t dn_args;
    gu_args.n_unique_hits = n_unique_hits;
    dn_args.n_unique_hits = n_unique_hits;

    int n_active_pairs = 0;
    for (int u = 0; u < n_unique_hits; ++u) {
        const uint32_t m = h_col_mask[u] & col_valid_mask;
        gu_args.d_gu[u]      = h_d_gu[u];
        gu_args.scale_gu[u]  = h_scale_gu ? h_scale_gu[u] : 1.0f;
        gu_args.col_mask[u]  = m;
        gu_args.pair_base[u] = (uint16_t)n_active_pairs;

        dn_args.d_down[u]    = h_d_down[u];
        dn_args.col_mask[u]  = m;
        dn_args.pair_base[u] = (uint16_t)n_active_pairs;
        const float sd = h_scale_down ? h_scale_down[u] : 1.0f;
        for (int c = 0; c < ncols; ++c) {
            dn_args.scale_down_w[u][c] = (m & (1u << c)) ? (sd * h_col_w[(size_t)c * n_unique_hits + u]) : 0.0f;
        }
        for (int c = ncols; c < INKLING2_MAX_NCOLS; ++c) {
            dn_args.scale_down_w[u][c] = 0.0f;
        }
        n_active_pairs += __builtin_popcount(m);
    }

    if (n_active_pairs == 0) {
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, (size_t)ncols * n_embd * sizeof(float), g_stream));
        return;
    }

    const inkling2_block_q8_1 *xq8 = (const inkling2_block_q8_1 *)d_xq8;
    const bool is_nvfp4 = (exps_type == INKLING2_GGML_TYPE_NVFP4);

    if (is_nvfp4) {
        switch (ncols) {
            case 1: launch_hit_experts_eval_q8_1_ncols<true, 1>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 2: launch_hit_experts_eval_q8_1_ncols<true, 2>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 3: launch_hit_experts_eval_q8_1_ncols<true, 3>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 4: launch_hit_experts_eval_q8_1_ncols<true, 4>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 5: launch_hit_experts_eval_q8_1_ncols<true, 5>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 6: launch_hit_experts_eval_q8_1_ncols<true, 6>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 7: launch_hit_experts_eval_q8_1_ncols<true, 7>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 8: launch_hit_experts_eval_q8_1_ncols<true, 8>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
        }
    } else {
        switch (ncols) {
            case 1: launch_hit_experts_eval_q8_1_ncols<false, 1>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 2: launch_hit_experts_eval_q8_1_ncols<false, 2>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 3: launch_hit_experts_eval_q8_1_ncols<false, 3>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 4: launch_hit_experts_eval_q8_1_ncols<false, 4>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 5: launch_hit_experts_eval_q8_1_ncols<false, 5>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 6: launch_hit_experts_eval_q8_1_ncols<false, 6>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 7: launch_hit_experts_eval_q8_1_ncols<false, 7>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            case 8: launch_hit_experts_eval_q8_1_ncols<false, 8>(gu_args, dn_args, xq8, d_act_scratch, d_act_q8_scratch, d_out, n_unique_hits, n_active_pairs, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
        }
    }
}

// -----------------------------------------------------------------------------
// 10. Batched logit softcap + device argmax: logit_softcap_argmax_f32_ncols
// -----------------------------------------------------------------------------
__global__ void inkling2_softcap_block_max_ncols_kernel(
        float * __restrict__ logits,
        float * __restrict__ block_max,
        int * __restrict__ block_idx,
        int vocab_unpadded,
        float softcap,
        int n_blocks_per_col) {
    const int i    = blockIdx.x * blockDim.x + threadIdx.x;
    const int c    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float *logits_c = logits + (size_t)c * vocab_unpadded;

    float v = -INFINITY;
    int   idx = i;
    if (i < vocab_unpadded) {
        v = logits_c[i];
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
            logits_c[i] = v;
        }
    }

#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, v, mask, 32);
        int   oi = __shfl_xor_sync(0xffffffff, idx, mask, 32);
        if (ov > v || (ov == v && oi < idx)) {
            v   = ov;
            idx = oi;
        }
    }

    __shared__ float s_max[8];
    __shared__ int   s_idx[8];
    if (lane == 0) {
        s_max[warp] = v;
        s_idx[warp] = idx;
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
        const size_t b_off = (size_t)c * n_blocks_per_col + blockIdx.x;
        block_max[b_off] = gm;
        block_idx[b_off] = gi;
    }
}

__global__ void inkling2_argmax_reduce_ncols_kernel(
        const float * __restrict__ block_max,
        const int * __restrict__ block_idx,
        int * __restrict__ best_tokens,
        int n_blocks_per_col) {
    const int c = blockIdx.x;
    const float *bm = block_max + (size_t)c * n_blocks_per_col;
    const int   *bi = block_idx + (size_t)c * n_blocks_per_col;

    float max_val  = -INFINITY;
    int   best_idx = 0;
    for (int i = threadIdx.x; i < n_blocks_per_col; i += blockDim.x) {
        const float v   = bm[i];
        const int   idx = bi[i];
        if (v > max_val || (v == max_val && idx < best_idx)) {
            max_val  = v;
            best_idx = idx;
        }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, max_val, mask, 32);
        int   oi = __shfl_xor_sync(0xffffffff, best_idx, mask, 32);
        if (ov > max_val || (ov == max_val && oi < best_idx)) {
            max_val  = ov;
            best_idx = oi;
        }
    }

    __shared__ float s_max[8];
    __shared__ int   s_idx[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_max[warp] = max_val;
        s_idx[warp] = best_idx;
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
        best_tokens[c] = gi;
    }
}

void inkling2_logit_softcap_argmax_f32_ncols(
        float *d_logits,
        float *d_block_max,
        int   *d_block_idx,
        int   *d_best_tokens,
        int    vocab_unpadded,
        float  softcap,
        int    ncols) {
    if (ncols <= 0 || vocab_unpadded <= 0) return;
    if (ncols == 1) {
        inkling2_logit_softcap_argmax_f32(d_logits, d_block_max, d_block_idx, d_best_tokens, vocab_unpadded, softcap);
        return;
    }
    const int threads = 256;
    const int blocks  = (vocab_unpadded + threads - 1) / threads;
    dim3 grid_max((unsigned)blocks, (unsigned)ncols, 1);
    inkling2_softcap_block_max_ncols_kernel<<<grid_max, threads, 0, g_stream>>>(
        d_logits, d_block_max, d_block_idx, vocab_unpadded, softcap, blocks);
    CUDA_CHECK_LAST();
    inkling2_argmax_reduce_ncols_kernel<<<ncols, 256, 0, g_stream>>>(
        d_block_max, d_block_idx, d_best_tokens, blocks);
    CUDA_CHECK_LAST();
}
