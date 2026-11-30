#include "inkling2_gpu.h"
#include "inkling2_kvq.cuh"
#include "cuda_check.h"
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static void inkling2_attn_init_default_split_buf(cudaStream_t s);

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
    if (!g_luts_ready) {
        pthread_once(&g_lut_once, init_luts_impl);
    }
    inkling2_attn_init_default_split_buf(0);
}

static cudaStream_t g_stream = 0;

void inkling2_gpu_set_stream(cudaStream_t s) {
    g_stream = s;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
        if (!g_luts_ready) {
            inkling2_gpu_init_luts();
        } else {
            inkling2_attn_init_default_split_buf(s);
        }
    }
}

// -----------------------------------------------------------------------------
// Cached env toggles & Q8Planes split-plane dense weight registry
// -----------------------------------------------------------------------------
static int g_q8_tc_enabled  = -1;
static int g_swz_moe_enabled = -1;

static int read_env_flag_default1(const char *name) {
    const char *v = getenv(name);
    if (!v || !*v) return 1;
    return (strcmp(v, "0") != 0) ? 1 : 0;
}

static int read_env_flag_default0(const char *name) {
    const char *v = getenv(name);
    if (!v || !*v) return 0;
    return (strcmp(v, "0") != 0) ? 1 : 0;
}

int inkling2_q8_tc_enabled(void) {
    int v = __atomic_load_n(&g_q8_tc_enabled, __ATOMIC_ACQUIRE);
    if (v < 0) {
        v = read_env_flag_default0("INKLING2_Q8_TC");
        __atomic_store_n(&g_q8_tc_enabled, v, __ATOMIC_RELEASE);
    }
    return v;
}

int inkling2_swz_moe_enabled(void) {
    int v = __atomic_load_n(&g_swz_moe_enabled, __ATOMIC_ACQUIRE);
    if (v < 0) {
        v = read_env_flag_default1("INKLING2_SWZ_MOE");
        __atomic_store_n(&g_swz_moe_enabled, v, __ATOMIC_RELEASE);
    }
    return v;
}

struct inkling2_q8_planes_t {
    const int8_t *codes;
    const half   *scales;
};

#define INKLING2_Q8P_TAB_SIZE 1024
struct inkling2_q8p_entry_t {
    const void *base;
    const half *scales;
    int         state; // 0 = empty, 1 = occupied, 2 = tombstone
};

static pthread_mutex_t       g_q8p_mu = PTHREAD_MUTEX_INITIALIZER;
static inkling2_q8p_entry_t  g_q8p_tab[INKLING2_Q8P_TAB_SIZE];

static inline uint32_t q8p_hash_ptr(const void *p) {
    uintptr_t x = (uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)(x & (INKLING2_Q8P_TAB_SIZE - 1));
}

static void q8p_register(const void *base, const half *scales) {
    pthread_mutex_lock(&g_q8p_mu);
    uint32_t idx = q8p_hash_ptr(base);
    int first_tomb = -1;
    for (int probe = 0; probe < INKLING2_Q8P_TAB_SIZE; ++probe) {
        uint32_t slot = (idx + (uint32_t)probe) & (INKLING2_Q8P_TAB_SIZE - 1);
        if (g_q8p_tab[slot].state == 0) {
            uint32_t dst = (first_tomb >= 0) ? (uint32_t)first_tomb : slot;
            g_q8p_tab[dst].base   = base;
            g_q8p_tab[dst].scales = scales;
            g_q8p_tab[dst].state  = 1;
            pthread_mutex_unlock(&g_q8p_mu);
            return;
        }
        if (g_q8p_tab[slot].state == 1 && g_q8p_tab[slot].base == base) {
            g_q8p_tab[slot].scales = scales;
            pthread_mutex_unlock(&g_q8p_mu);
            return;
        }
        if (g_q8p_tab[slot].state == 2 && first_tomb < 0) {
            first_tomb = (int)slot;
        }
    }
    if (first_tomb >= 0) {
        g_q8p_tab[first_tomb].base   = base;
        g_q8p_tab[first_tomb].scales = scales;
        g_q8p_tab[first_tomb].state  = 1;
        pthread_mutex_unlock(&g_q8p_mu);
        return;
    }
    pthread_mutex_unlock(&g_q8p_mu);
    fprintf(stderr, "[INKLING2 GPU] ERROR: Q8Planes registry full\n");
    abort();
}

static const half *q8p_lookup(const void *base) {
    if (!base) return NULL;
    pthread_mutex_lock(&g_q8p_mu);
    uint32_t idx = q8p_hash_ptr(base);
    for (int probe = 0; probe < INKLING2_Q8P_TAB_SIZE; ++probe) {
        uint32_t slot = (idx + (uint32_t)probe) & (INKLING2_Q8P_TAB_SIZE - 1);
        int st = g_q8p_tab[slot].state;
        if (st == 0) break;
        if (st == 1 && g_q8p_tab[slot].base == base) {
            const half *sc = g_q8p_tab[slot].scales;
            pthread_mutex_unlock(&g_q8p_mu);
            return sc;
        }
    }
    pthread_mutex_unlock(&g_q8p_mu);
    return NULL;
}

void inkling2_q8_0_unregister_dense(const void *d_ptr) {
    if (!d_ptr) return;
    pthread_mutex_lock(&g_q8p_mu);
    uint32_t idx = q8p_hash_ptr(d_ptr);
    for (int probe = 0; probe < INKLING2_Q8P_TAB_SIZE; ++probe) {
        uint32_t slot = (idx + (uint32_t)probe) & (INKLING2_Q8P_TAB_SIZE - 1);
        int st = g_q8p_tab[slot].state;
        if (st == 0) break;
        if (st == 1 && g_q8p_tab[slot].base == d_ptr) {
            g_q8p_tab[slot].base   = NULL;
            g_q8p_tab[slot].scales = NULL;
            g_q8p_tab[slot].state  = 2;
            break;
        }
    }
    pthread_mutex_unlock(&g_q8p_mu);
}

void inkling2_q8_0_upload_dense(
        const void *h_data,
        size_t      size_bytes,
        int         in_dim,
        int         total_rows,
        void      **d_out) {
    if (!h_data || !d_out || size_bytes == 0) return;
    void *d_ptr = NULL;
    CUDA_CHECK(cudaMalloc(&d_ptr, size_bytes));

    const int nblk = (in_dim > 0) ? (in_dim / QK8_0) : 0;
    const size_t expected_bytes = (size_t)total_rows * (size_t)nblk * sizeof(block_q8_0);
    if (!inkling2_q8_tc_enabled() ||
        in_dim <= 0 || (in_dim % QK8_0) != 0 ||
        total_rows < 16 || expected_bytes != size_bytes) {
        CUDA_CHECK(cudaMemcpy(d_ptr, h_data, size_bytes, cudaMemcpyHostToDevice));
        *d_out = d_ptr;
        return;
    }

    // Repack Q8_0 (d, qs[32]) into 16B-aligned split planes inside the exact same byte footprint:
    //   codes[total_rows * in_dim] followed by half scales[total_rows * (in_dim / 32)].
    const size_t codes_bytes = (size_t)total_rows * (size_t)in_dim;
    int8_t   *d_codes  = (int8_t *)d_ptr;
    uint16_t *d_scales = (uint16_t *)(d_codes + codes_bytes);

    const size_t chunk_rows = 4096;
    const size_t n_chunk = ((size_t)total_rows < chunk_rows) ? (size_t)total_rows : chunk_rows;
    int8_t   *h_codes  = (int8_t *)malloc(n_chunk * (size_t)in_dim);
    uint16_t *h_scales = (uint16_t *)malloc(n_chunk * (size_t)nblk * sizeof(uint16_t));
    if (!h_codes || !h_scales) {
        free(h_codes);
        free(h_scales);
        fprintf(stderr, "[INKLING2 GPU] host OOM repacking Q8Planes (%d x %d)\n", total_rows, in_dim);
        abort();
    }

    const block_q8_0 *src = (const block_q8_0 *)h_data;
    for (size_t r0 = 0; r0 < (size_t)total_rows; r0 += n_chunk) {
        size_t nr = (size_t)total_rows - r0;
        if (nr > n_chunk) nr = n_chunk;
        const size_t nb_chunk = nr * (size_t)nblk;
        const block_q8_0 *sb = src + r0 * (size_t)nblk;
        for (size_t i = 0; i < nb_chunk; ++i) {
            h_scales[i] = sb[i].d;
            memcpy(h_codes + i * QK8_0, sb[i].qs, QK8_0);
        }
        CUDA_CHECK(cudaMemcpy(d_codes  + r0 * (size_t)in_dim, h_codes,  nr * (size_t)in_dim,            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scales + r0 * (size_t)nblk,   h_scales, nb_chunk * sizeof(uint16_t),    cudaMemcpyHostToDevice));
    }

    free(h_codes);
    free(h_scales);
    q8p_register(d_ptr, reinterpret_cast<const half *>(d_scales));
    *d_out = d_ptr;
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

// -----------------------------------------------------------------------------
// H80: Ampere sm_80+ L1/L2 evict_first streaming weight load helpers (INKLING2_L2_EVICT)
// -----------------------------------------------------------------------------
static int l2_evict_enabled(void) {
    static int cached = -1;
    int v = cached;
    if (v < 0) {
        const char *e = getenv("INKLING2_L2_EVICT");
        v = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
        cached = v;
    }
    return v;
}

template <bool L2_EVICT>
static __device__ __forceinline__ uint8_t ldg_weight_u8(const uint8_t *ptr) {
#if __CUDA_ARCH__ >= 800
    if constexpr (L2_EVICT) {
        uint32_t r;
        uint64_t policy;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        asm("ld.global.nc.L1::evict_first.L2::cache_hint.u8 %0, [%1], %2;"
            : "=r"(r) : "l"(__cvta_generic_to_global(ptr)), "l"(policy));
        return (uint8_t)r;
    }
#endif
    return *ptr;
}

template <bool L2_EVICT>
static __device__ __forceinline__ uint16_t ldg_weight_u16(const uint16_t *ptr) {
#if __CUDA_ARCH__ >= 800
    if constexpr (L2_EVICT) {
        uint16_t r;
        uint64_t policy;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        asm("ld.global.nc.L1::evict_first.L2::cache_hint.b16 %0, [%1], %2;"
            : "=h"(r) : "l"(__cvta_generic_to_global(ptr)), "l"(policy));
        return r;
    }
#endif
    return *ptr;
}

template <bool L2_EVICT>
static __device__ __forceinline__ uint32_t ldg_weight_u32(const uint32_t *ptr) {
#if __CUDA_ARCH__ >= 800
    if constexpr (L2_EVICT) {
        uint32_t r;
        uint64_t policy;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        asm("ld.global.nc.L1::evict_first.L2::cache_hint.b32 %0, [%1], %2;"
            : "=r"(r) : "l"(__cvta_generic_to_global(ptr)), "l"(policy));
        return r;
    }
#endif
    return *ptr;
}

template <bool L2_EVICT>
static __device__ __forceinline__ int get_int_b2_w(const void *x, int i32) {
    const uint16_t *x16 = (const uint16_t *)x; // block_q8_0 is 34B -> 2-byte aligned
    const uint32_t lo = ldg_weight_u16<L2_EVICT>(x16 + 2 * i32 + 0);
    const uint32_t hi = ldg_weight_u16<L2_EVICT>(x16 + 2 * i32 + 1);
    return (int)(lo | (hi << 16));
}

template <bool L2_EVICT>
static __device__ __forceinline__ int get_int_b4_w(const void *x, int i32) {
    return (int)ldg_weight_u32<L2_EVICT>((const uint32_t *)x + i32);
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

template <bool L2_EVICT>
static __device__ __forceinline__ float vec_dot_q8_0_q8_1_c(
        const block_q8_0 * __restrict__ bq8_0,
        const inkling2_block_q8_1 * __restrict__ bq8_1,
        int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < INKLING2_VDR_Q8_0_Q8_1; ++i) {
        const int v = get_int_b2_w<L2_EVICT>(bq8_0->qs, iqs + i);
        const int u = get_int_b4_c(bq8_1->qs, iqs + i);
        sumi = __dp4a(v, u, sumi);
    }
    return half_bits_to_f32(ldg_weight_u16<L2_EVICT>(&bq8_0->d)) * __low2float(bq8_1->ds) * (float)sumi;
}

template <bool L2_EVICT>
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
        const int2 v0  = get_int_from_table_16_fp4(get_int_b4_w<L2_EVICT>(bq4->qs, iqs0));
        const int2 v1  = get_int_from_table_16_fp4(get_int_b4_w<L2_EVICT>(bq4->qs, iqs1));
        const inkling2_block_q8_1 *bq8 = bq8_1 + (is >> 1);
        const int i8   = (is & 1) << 2;

        int sumi = __dp4a(v0.x, get_int_b4_c(bq8->qs, i8 + 0), 0);
        sumi     = __dp4a(v0.y, get_int_b4_c(bq8->qs, i8 + 2), sumi);
        sumi     = __dp4a(v1.x, get_int_b4_c(bq8->qs, i8 + 1), sumi);
        sumi     = __dp4a(v1.y, get_int_b4_c(bq8->qs, i8 + 3), sumi);

        const float d = ue4m3_to_fp32_dev(ldg_weight_u8<L2_EVICT>(&bq4->d[is])) * __low2float(bq8->ds);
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
template <int ROWS_PER_BLOCK, bool L2_EVICT>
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
        const float d = half_bits_to_f32(ldg_weight_u16<L2_EVICT>(&blk->d));
        const float xv = x[b * QK8_0 + lane];
        const int8_t qv = (int8_t)ldg_weight_u8<L2_EVICT>((const uint8_t *)&blk->qs[lane]);
        sum = fmaf(d * (float)qv, xv, sum);
    }
    sum = warp_reduce_sum_f(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

template <int ROWS_PER_BLOCK>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_q8p_f32_kernel(
        inkling2_q8_planes_t w,
        const float * __restrict__ x,
        float * __restrict__ y,
        int nblk,
        int out_dim) {
    const int row  = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const int in_dim = nblk * QK8_0;
    const int8_t * __restrict__ rc = w.codes  + (size_t)row * in_dim;
    const half   * __restrict__ rs = w.scales + (size_t)row * nblk;

    float sum = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        const float d  = __half2float(rs[b]);
        const float xv = x[b * QK8_0 + lane];
        sum = fmaf(d * (float)rc[b * QK8_0 + lane], xv, sum);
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
    const half *scales = q8p_lookup(d_w);
    if (scales) {
        inkling2_q8_planes_t wp{ (const int8_t *)d_w, scales };
        inkling2_q8p_f32_kernel<RPB><<<grid, block, 0, g_stream>>>(wp, d_x, d_y, nblk, out_dim);
    } else if (l2_evict_enabled()) {
        inkling2_mat_vec_q8_0_kernel<RPB, true><<<grid, block, 0, g_stream>>>(
            (const block_q8_0 *)d_w, d_x, d_y, nblk, out_dim);
    } else {
        inkling2_mat_vec_q8_0_kernel<RPB, false><<<grid, block, 0, g_stream>>>(
            (const block_q8_0 *)d_w, d_x, d_y, nblk, out_dim);
    }
    CUDA_CHECK_LAST();
}

// 4-chain DP4A kernel over Q8Planes for ncols = 1..3 (bit-identical reduction to MMA kernel):
// y[col][row] = (c0 + c1) + (c2 + c3), chain c accumulating blocks kbx = c, c + 4, ...
template <int NC, bool NB_MULT_8>
__launch_bounds__(128)
__global__ void inkling2_q8p_chain_gemv_kernel(
        inkling2_q8_planes_t w,
        const inkling2_block_q8_1 * __restrict__ x,
        float * __restrict__ y,
        int n_in,
        int out_dim) {
    const int lane = threadIdx.x & 31;
    const int gi   = lane >> 2;
    const int q    = lane & 3;
    const int row  = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    const int nb   = n_in / QK8_0;
    const bool valid = row < out_dim;
    const int r    = valid ? row : (out_dim - 1);
    const int2 *wc = reinterpret_cast<const int2 *>(w.codes + (size_t)r * n_in) + q;
    const half *ws = w.scales + (size_t)r * nb;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

#pragma unroll 2
    for (int kb0 = 0; kb0 < nb; kb0 += 8) {
        const int kbx = kb0 + gi;
        const bool act_lane = NB_MULT_8 || (kbx < nb);
        int2  wq = make_int2(0, 0);
        float dw = 0.0f;
        if (act_lane) {
            wq = __ldg(wc + 4 * kbx);
            dw = __half2float(__ldg(ws + kbx));
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int   v  = 0;
            float sc = 0.0f;
            if (act_lane) {
                const inkling2_block_q8_1 *xb = x + (size_t)c * nb + kbx;
                const int *u = reinterpret_cast<const int *>(xb->qs) + 2 * q;
                v  = __dp4a(wq.x, u[0], __dp4a(wq.y, u[1], 0));
                sc = __fmul_rn(dw, __low2float(xb->ds));
            }
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            const int   v_hi  = __shfl_down_sync(0xffffffffu, v, 16);
            const float sc_hi = __shfl_down_sync(0xffffffffu, sc, 16);
            if (NB_MULT_8 || (kb0 + 4 < nb)) {
                acc[c] = fmaf(sc_hi, float(v_hi), fmaf(sc, float(v), acc[c]));
            } else if (kb0 + (gi & 3) < nb) {
                acc[c] = fmaf(sc, float(v), acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float a1  = __shfl_down_sync(0xffffffffu, acc[c], 4);
        const float s01 = __fadd_rn(acc[c], a1);
        const float s23 = __shfl_down_sync(0xffffffffu, s01, 8);
        if (valid && lane == 0) {
            y[(size_t)c * out_dim + row] = __fadd_rn(s01, s23);
        }
    }
}

// Generic Q8Planes DP4A fallback when in_dim % 128 != 0 or out_dim < 16.
template <int ROWS_PER_BLOCK, int NCOLS>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_q8p_dp4a_ncols_kernel(
        inkling2_q8_planes_t w,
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
    const int in_dim = nblk * QK8_0;
    const int2 * __restrict__ wc = reinterpret_cast<const int2 *>(w.codes + (size_t)row * in_dim) + (lane % tpsb);
    const half * __restrict__ ws = w.scales + (size_t)row * nblk;

    float tmp[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) tmp[c] = 0.0f;

    for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
        const int2  wq = __ldg(wc + 4 * kbx);
        const float dw = __half2float(__ldg(ws + kbx));
        const int   kqs = vdr * (lane % tpsb);
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const inkling2_block_q8_1 *xb = x + (size_t)c * nblk + kbx;
            const int *u = reinterpret_cast<const int *>(xb->qs) + kqs;
            int sumi = __dp4a(wq.x, u[0], __dp4a(wq.y, u[1], 0));
            tmp[c] += dw * __low2float(xb->ds) * (float)sumi;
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

template <int ROWS_PER_BLOCK, bool L2_EVICT>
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
        tmp += vec_dot_q8_0_q8_1_c<L2_EVICT>(rw + kbx, x + kbx, kqs);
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
    if (out_dim <= 0) return;
    const int nblk = in_dim / QK8_0;
    const half *scales = q8p_lookup(d_w);
    if (scales) {
        inkling2_q8_planes_t wp{ (const int8_t *)d_w, scales };
        const inkling2_block_q8_1 *x = (const inkling2_block_q8_1 *)d_xq8;
        if (in_dim % 256 == 0) {
            inkling2_q8p_chain_gemv_kernel<1, true><<<dim3((unsigned)((out_dim + 3) / 4)), dim3(128), 0, g_stream>>>(
                wp, x, d_y, in_dim, out_dim);
        } else if (in_dim % 128 == 0) {
            inkling2_q8p_chain_gemv_kernel<1, false><<<dim3((unsigned)((out_dim + 3) / 4)), dim3(128), 0, g_stream>>>(
                wp, x, d_y, in_dim, out_dim);
        } else {
            constexpr int RPB = 4;
            inkling2_q8p_dp4a_ncols_kernel<RPB, 1><<<dim3((unsigned)((out_dim + RPB - 1) / RPB)), dim3(32, RPB), 0, g_stream>>>(
                wp, x, d_y, nblk, out_dim);
        }
        CUDA_CHECK_LAST();
        return;
    }

    const int evict = l2_evict_enabled();
    if (out_dim >= 65536) {
        constexpr int RPB = 8;
        dim3 block(32, RPB, 1);
        dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
        if (evict) {
            inkling2_mat_vec_q8_0_q8_1_kernel<RPB, true><<<grid, block, 0, g_stream>>>(
                (const block_q8_0 *)d_w, (const inkling2_block_q8_1 *)d_xq8, d_y, nblk, out_dim);
        } else {
            inkling2_mat_vec_q8_0_q8_1_kernel<RPB, false><<<grid, block, 0, g_stream>>>(
                (const block_q8_0 *)d_w, (const inkling2_block_q8_1 *)d_xq8, d_y, nblk, out_dim);
        }
    } else {
        constexpr int RPB = 4;
        dim3 block(32, RPB, 1);
        dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
        if (evict) {
            inkling2_mat_vec_q8_0_q8_1_kernel<RPB, true><<<grid, block, 0, g_stream>>>(
                (const block_q8_0 *)d_w, (const inkling2_block_q8_1 *)d_xq8, d_y, nblk, out_dim);
        } else {
            inkling2_mat_vec_q8_0_q8_1_kernel<RPB, false><<<grid, block, 0, g_stream>>>(
                (const block_q8_0 *)d_w, (const inkling2_block_q8_1 *)d_xq8, d_y, nblk, out_dim);
        }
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

template <bool L2_EVICT>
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
        const uint8_t q = ldg_weight_u8<L2_EVICT>(&blk->qs[lane]);
        const float d   = c_ue4m3_lut[ldg_weight_u8<L2_EVICT>(&blk->d[s])];
        const float v0  = c_fp4_lut[q & 0x0F];
        const float v1  = c_fp4_lut[q >> 4];
        const float *xb = x + b * 64;
        sum = fmaf(d, fmaf(v0, xb[x_off0], v1 * xb[x_off1]), sum);
    }
    return warp_reduce_sum_f(sum);
}

template <int ROWS_PER_BLOCK, bool L2_EVICT>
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
    float sum = nvfp4_row_dot_warp<L2_EVICT>(rw, x, nblk, lane);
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
    if (l2_evict_enabled()) {
        inkling2_mat_vec_nvfp4_kernel<RPB, true><<<grid, block, 0, g_stream>>>(
            (const inkling2_block_nvfp4 *)d_w, d_x, d_y, nblk, out_dim, scale);
    } else {
        inkling2_mat_vec_nvfp4_kernel<RPB, false><<<grid, block, 0, g_stream>>>(
            (const inkling2_block_nvfp4 *)d_w, d_x, d_y, nblk, out_dim, scale);
    }
    CUDA_CHECK_LAST();
}

template <bool L2_EVICT>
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
        sum += vec_dot_nvfp4_q8_1_c<L2_EVICT>(rw + kbx, xq8 + kbx * 2, kqs);
    }
    return warp_reduce_sum_f(sum);
}

template <int ROWS_PER_BLOCK, bool L2_EVICT>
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
    float sum = nvfp4_row_dot_q8_1_warp<L2_EVICT>(rw, xq8, nblk, lane);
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
    if (l2_evict_enabled()) {
        inkling2_mat_vec_nvfp4_q8_1_kernel<RPB, true><<<grid, block, 0, g_stream>>>(
            (const inkling2_block_nvfp4 *)d_w, (const inkling2_block_q8_1 *)d_xq8, d_y, nblk, out_dim, scale);
    } else {
        inkling2_mat_vec_nvfp4_q8_1_kernel<RPB, false><<<grid, block, 0, g_stream>>>(
            (const inkling2_block_nvfp4 *)d_w, (const inkling2_block_q8_1 *)d_xq8, d_y, nblk, out_dim, scale);
    }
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
// H80: Fused mix + optional residual pre-add + optional RMSNorm + optional Q8_1
// -----------------------------------------------------------------------------
struct inkling2_fused_mix_args_t {
    const float         *states[INKLING2_MAX_MIX_STATES];
    const float         *last_a;
    const float         *last_b;
    float               *last_out;
    const float         *query;
    const float         *norm_w[4];
    float               *norm_out[4];
    inkling2_block_q8_1 *xq8;
    int                  n_states;
    int                  n_queries;
    int                  has_norm;
};

template <int MAX_IT>
__launch_bounds__(256)
__global__ void inkling2_mix_rmsnorm_q8_1_kernel(
        inkling2_fused_mix_args_t args,
        int n_embd,
        float eps) {
    const int c    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int N    = args.n_states;
    const int n_q  = args.n_queries;
    const size_t col_off = (size_t)c * n_embd;

    __shared__ float s_inv_rms[INKLING2_MAX_MIX_STATES];
    __shared__ float s_scores[4][INKLING2_MAX_MIX_STATES];
    __shared__ float s_warp_sq[8];
    __shared__ float s_warp_qd[4][8];
    __shared__ float s_w[INKLING2_MAX_MIX_STATES];
    __shared__ float s_norm_inv_rms;

    float last_reg[MAX_IT];

    // Pass 1: score every state (and optionally materialize last_a + last_b -> last_out)
    for (int s = 0; s < N; ++s) {
        const bool is_last = (s == N - 1);
        const float *xs = (is_last && args.last_a) ? nullptr : (args.states[s] + col_off);
        float sq = 0.0f;
        float qdot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int it = 0; it < MAX_IT; ++it) {
            const int i = tid + it * 256;
            if (i < n_embd) {
                float xv;
                if (xs) {
                    xv = xs[i];
                } else {
                    xv = args.last_a[col_off + i];
                    if (args.last_b) xv = xv + args.last_b[col_off + i];
                }
                if (is_last) {
                    if (args.last_out) args.last_out[col_off + i] = xv;
                    last_reg[it] = xv;
                }
                sq = fmaf(xv, xv, sq);
                for (int q = 0; q < n_q; ++q) {
                    qdot[q] = fmaf(xv, args.query[(size_t)q * n_embd + i], qdot[q]);
                }
            }
        }

        sq = warp_reduce_sum_f(sq);
        for (int q = 0; q < n_q; ++q) {
            qdot[q] = warp_reduce_sum_f(qdot[q]);
        }
        if (lane == 0) {
            s_warp_sq[warp] = sq;
            for (int q = 0; q < n_q; ++q) {
                s_warp_qd[q][warp] = qdot[q];
            }
        }
        __syncthreads();

        if (tid == 0) {
            float tot_sq = 0.0f;
            for (int k = 0; k < 8; ++k) tot_sq += s_warp_sq[k];
            const float inv_rms = rsqrtf(tot_sq / (float)n_embd + eps);
            const float scale   = inv_rms * rsqrtf((float)n_embd);
            s_inv_rms[s] = inv_rms;
            for (int q = 0; q < n_q; ++q) {
                float tot_dot = 0.0f;
                for (int k = 0; k < 8; ++k) tot_dot += s_warp_qd[q][k];
                s_scores[q][s] = tot_dot * scale;
            }
        }
        __syncthreads();
    }

    // Pass 2: per query -> softmax + combine + optional RMSNorm + optional Q8_1
    for (int q = 0; q < n_q; ++q) {
        if (tid == 0) {
            const float *sc = s_scores[q];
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
                s_w[s] = s_w[s] * inv_sum * s_inv_rms[s];
            }
        }
        __syncthreads();

        float mixed[MAX_IT];
#pragma unroll
        for (int it = 0; it < MAX_IT; ++it) {
            const int i = tid + it * 256;
            if (i < n_embd) {
                float acc = 0.0f;
                for (int s = 0; s < N - 1; ++s) {
                    acc = fmaf(s_w[s], args.states[s][col_off + i], acc);
                }
                acc = fmaf(s_w[N - 1], last_reg[it], acc);
                mixed[it] = acc;
            }
        }

        if (!args.has_norm) {
            float *oq = args.norm_out[q] + col_off;
#pragma unroll
            for (int it = 0; it < MAX_IT; ++it) {
                const int i = tid + it * 256;
                if (i < n_embd) {
                    oq[i] = mixed[it];
                }
            }
        } else {
            float nsq = 0.0f;
#pragma unroll
            for (int it = 0; it < MAX_IT; ++it) {
                const int i = tid + it * 256;
                if (i < n_embd) {
                    const float val = mixed[it];
                    nsq = fmaf(val, val, nsq);
                }
            }
            nsq = warp_reduce_sum_f(nsq);
            if (lane == 0) s_warp_sq[warp] = nsq;
            __syncthreads();

            if (tid == 0) {
                float tot = 0.0f;
                for (int k = 0; k < 8; ++k) tot += s_warp_sq[k];
                s_norm_inv_rms = rsqrtf(tot / (float)n_embd + eps);
            }
            __syncthreads();

            const float inv_rms = s_norm_inv_rms;
            const float *nw = args.norm_w[q];
            float *oq = args.norm_out[q] + col_off;
            const bool do_q8 = (q == 0 && args.xq8 != nullptr);
            inkling2_block_q8_1 *xq8_col = do_q8 ? (args.xq8 + (size_t)c * (n_embd / INKLING2_QK8_1)) : nullptr;

#pragma unroll
            for (int it = 0; it < MAX_IT; ++it) {
                const int i = tid + it * 256;
                if (i < n_embd) {
                    const float y = nw ? (mixed[it] * inv_rms * nw[i]) : (mixed[it] * inv_rms);
                    oq[i] = y;
                    if (do_q8) {
                        float amax = fabsf(y);
                        float sum  = y;
#pragma unroll
                        for (int mask = 16; mask > 0; mask >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask, 32));
                            sum += __shfl_xor_sync(0xffffffff, sum, mask, 32);
                        }
                        const float d  = amax / 127.0f;
                        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
                        const int8_t qi = (int8_t)__float2int_rn(y * id);
                        const int blk = i >> 5;
                        xq8_col[blk].qs[lane] = qi;
                        if (lane == 0) {
                            xq8_col[blk].ds = make_half2(__float2half(d), __float2half(sum));
                        }
                    }
                }
            }
        }
        if (q + 1 < n_q) __syncthreads();
    }
}

void inkling2_mix_rmsnorm_q8_1_f32_ncols(
        const float *const *h_states,
        int                 n_states,
        const float        *d_last_a,
        const float        *d_last_b,
        float              *d_last_out,
        const float        *d_query,
        const float *const *h_norm_w,
        float *const       *h_norm_out,
        void               *d_xq8,
        int                 n_embd,
        int                 n_queries,
        float               eps,
        int                 ncols) {
    if (ncols <= 0 || n_embd <= 0) return;
    if (n_states <= 0 || n_states > INKLING2_MAX_MIX_STATES || n_queries <= 0 || n_queries > 4 ||
        n_embd > 4096 || (d_xq8 && (n_embd % INKLING2_QK8_1 != 0))) {
        fprintf(stderr, "[INKLING2 GPU] mix_rmsnorm_q8_1: invalid n_states=%d n_queries=%d n_embd=%d\n",
                n_states, n_queries, n_embd);
        abort();
    }

    inkling2_fused_mix_args_t args;
    for (int s = 0; s < n_states; ++s) {
        args.states[s] = h_states ? h_states[s] : nullptr;
    }
    args.last_a    = d_last_a;
    args.last_b    = d_last_b;
    args.last_out  = d_last_out;
    args.query     = d_query;
    args.has_norm  = (h_norm_w != nullptr) ? 1 : 0;
    for (int q = 0; q < n_queries; ++q) {
        args.norm_w[q]   = h_norm_w ? h_norm_w[q] : nullptr;
        args.norm_out[q] = h_norm_out[q];
    }
    for (int q = n_queries; q < 4; ++q) {
        args.norm_w[q]   = nullptr;
        args.norm_out[q] = nullptr;
    }
    args.xq8       = (inkling2_block_q8_1 *)d_xq8;
    args.n_states  = n_states;
    args.n_queries = n_queries;

    if (n_embd <= 9 * 256) {
        inkling2_mix_rmsnorm_q8_1_kernel<9><<<ncols, 256, 0, g_stream>>>(args, n_embd, eps);
    } else {
        inkling2_mix_rmsnorm_q8_1_kernel<16><<<ncols, 256, 0, g_stream>>>(args, n_embd, eps);
    }
    CUDA_CHECK_LAST();
}

void inkling2_mix_rmsnorm_q8_1_f32(
        const float *const *h_states,
        int                 n_states,
        const float        *d_last_a,
        const float        *d_last_b,
        float              *d_last_out,
        const float        *d_query,
        const float *const *h_norm_w,
        float *const       *h_norm_out,
        void               *d_xq8,
        int                 n_embd,
        int                 n_queries,
        float               eps) {
    inkling2_mix_rmsnorm_q8_1_f32_ncols(
        h_states, n_states, d_last_a, d_last_b, d_last_out,
        d_query, h_norm_w, h_norm_out, d_xq8, n_embd, n_queries, eps, 1);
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

template <int KVF>
__global__ void inkling2_kv_write_q_kernel(
        const float * __restrict__ k,
        const float * __restrict__ v,
        void * __restrict__ k_cache,
        void * __restrict__ v_cache,
        void * __restrict__ k_scale,
        void * __restrict__ v_scale,
        int n_head_kv,
        int kv_cap,
        int is_swa,
        int pos0_val,
        const int * __restrict__ d_pos0,
        int ncols) {
    constexpr int HD = 128;
    const int kv_h = blockIdx.x;
    const int c    = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (kv_h >= n_head_kv || c >= ncols) return;
    if (is_swa && c < ncols - kv_cap) return;

    const int pos0      = d_pos0 ? *d_pos0 : pos0_val;
    const int pos       = pos0 + c;
    const int write_idx = is_swa ? (pos % kv_cap) : pos;

    const size_t src_off = ((size_t)c * n_head_kv + kv_h) * HD + lane * 4;
    const float *kp = k + src_off;
    const float *vp = v + src_off;
    float k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
    float v0 = vp[0], v1 = vp[1], v2 = vp[2], v3 = vp[3];

    wht128_warp_f4(k0, k1, k2, k3);
    wht128_warp_f4(v0, v1, v2, v3);

    const size_t row_idx = (size_t)kv_h * kv_cap + (size_t)write_idx;
    kvq_write_q8_f4((int8_t *)k_cache + row_idx * HD, (__half *)k_scale + row_idx, k0, k1, k2, k3);
    if constexpr (KVF == INKLING2_KV_Q8) {
        kvq_write_q8_f4((int8_t *)v_cache + row_idx * HD, (__half *)v_scale + row_idx, v0, v1, v2, v3);
    } else {
        kvq_write_q4_f4((uint8_t *)v_cache + row_idx * 64u, (__half *)v_scale + row_idx * 4u, v0, v1, v2, v3);
    }
}

template <int KVF = INKLING2_KV_F16>
__global__ void inkling2_attn_decode_f16_kernel(
        const float * __restrict__ q,
        const float * __restrict__ r,
        const float * __restrict__ rel_bias,
        const float * __restrict__ sinks,
        const float * __restrict__ gate,
        const void * __restrict__ k_cache,
        const void * __restrict__ v_cache,
        const void * __restrict__ k_scale,
        const void * __restrict__ v_scale,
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
    float q0 = qh[lane +  0];
    float q1 = qh[lane + 32];
    float q2 = qh[lane + 64];
    float q3 = qh[lane + 96];
    if constexpr (KVF != INKLING2_KV_F16) {
        wht128_warp_strided(q0, q1, q2, q3);
    }

    const __half *k_base_h = (const __half *)k_cache + (size_t)kv_h * kv_cap * HD;
    const __half *v_base_h = (const __half *)v_cache + (size_t)kv_h * kv_cap * HD;
    const int8_t *k_base_q8 = (const int8_t *)k_cache + (size_t)kv_h * kv_cap * HD;
    const __half *ks_base   = (const __half *)k_scale + (size_t)kv_h * kv_cap;
    const int8_t *v_base_q8 = (const int8_t *)v_cache + (size_t)kv_h * kv_cap * HD;
    const uint8_t *v_base_q4 = (const uint8_t *)v_cache + (size_t)kv_h * kv_cap * 64u;
    const __half *vs_base   = (const __half *)v_scale + (size_t)kv_h * kv_cap * ((KVF == INKLING2_KV_K8V4) ? 4u : 1u);

    // Virtual 0 sink lives in warp 0's initial state (m=0, l=1, o=0).
    float m_w = (warp == 0) ? 0.0f : -INFINITY;
    float l_w = (warp == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const float r_lane = (lane < n_rel) ? s_R[lane] : 0.0f;

    for (int step = warp; step < kv_len; step += NW) {
        const int kv_pos   = ring_start + step;
        const int read_idx = is_swa ? (kv_pos % kv_cap) : kv_pos;
        float k0, k1, k2, k3;
        float v0, v1, v2, v3;
        if constexpr (KVF == INKLING2_KV_F16) {
            const size_t off = (size_t)read_idx * HD + lane;
            k0 = __half2float(k_base_h[off +  0]);
            k1 = __half2float(k_base_h[off + 32]);
            k2 = __half2float(k_base_h[off + 64]);
            k3 = __half2float(k_base_h[off + 96]);
            v0 = __half2float(v_base_h[off +  0]);
            v1 = __half2float(v_base_h[off + 32]);
            v2 = __half2float(v_base_h[off + 64]);
            v3 = __half2float(v_base_h[off + 96]);
        } else {
            kvq_read_q8_strided(k_base_q8 + (size_t)read_idx * HD, ks_base + read_idx, k0, k1, k2, k3);
            if constexpr (KVF == INKLING2_KV_Q8) {
                kvq_read_q8_strided(v_base_q8 + (size_t)read_idx * HD, vs_base + read_idx, v0, v1, v2, v3);
            } else {
                kvq_read_q4_strided(v_base_q4 + (size_t)read_idx * 64u, vs_base + (size_t)read_idx * 4u, v0, v1, v2, v3);
            }
        }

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
        o0  = o0 * alpha + beta * v0;
        o1  = o1 * alpha + beta * v1;
        o2  = o2 * alpha + beta * v2;
        o3  = o3 * alpha + beta * v3;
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

    if constexpr (KVF == INKLING2_KV_F16) {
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
    } else {
        if (warp == 0) {
            float m_glob = s_m[0];
            for (int w = 1; w < NW; ++w) {
                if (s_l[w] > 0.0f && s_m[w] > m_glob) {
                    m_glob = s_m[w];
                }
            }
            float l_glob = 0.0f;
            float ov0 = 0.0f, ov1 = 0.0f, ov2 = 0.0f, ov3 = 0.0f;
            for (int w = 0; w < NW; ++w) {
                if (s_l[w] > 0.0f) {
                    const float sc = expf(s_m[w] - m_glob);
                    l_glob += s_l[w] * sc;
                    ov0 += s_o[w][lane +  0] * sc;
                    ov1 += s_o[w][lane + 32] * sc;
                    ov2 += s_o[w][lane + 64] * sc;
                    ov3 += s_o[w][lane + 96] * sc;
                }
            }
            ov0 /= l_glob; ov1 /= l_glob; ov2 /= l_glob; ov3 /= l_glob;
            wht128_warp_strided(ov0, ov1, ov2, ov3);
            const size_t base_out = (size_t)h * HD;
            out[base_out + lane +  0] = ov0 * (1.0f / (1.0f + expf(-gate[base_out + lane +  0])));
            out[base_out + lane + 32] = ov1 * (1.0f / (1.0f + expf(-gate[base_out + lane + 32])));
            out[base_out + lane + 64] = ov2 * (1.0f / (1.0f + expf(-gate[base_out + lane + 64])));
            out[base_out + lane + 96] = ov3 * (1.0f / (1.0f + expf(-gate[base_out + lane + 96])));
        }
    }
}

// -----------------------------------------------------------------------------
// H76: GQA-grouped Split-K attention + Shared-KV multi-column verify attention
// -----------------------------------------------------------------------------
static int g_inkling2_split_attn = -1;

static int inkling2_split_attn_enabled(void) {
    int v = g_inkling2_split_attn;
    if (__builtin_expect(v < 0, 0)) {
        const char *e = getenv("INKLING2_SPLIT_ATTN");
        v = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
        g_inkling2_split_attn = v;
    }
    return v;
}

static void   *g_attn_split_buf = nullptr;
static float  *g_attn_split_m   = nullptr;
static float  *g_attn_split_l   = nullptr;
static float  *g_attn_split_o   = nullptr;
static size_t  g_attn_split_cap = 0; // entries in (ncols * n_head * n_splits)
static pthread_mutex_t g_attn_split_mu = PTHREAD_MUTEX_INITIALIZER;

static bool inkling2_attn_split_buf_ensure(size_t need_entries, cudaStream_t s) {
    if (__builtin_expect(g_attn_split_cap >= need_entries, 1)) {
        return true;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    pthread_mutex_lock(&g_attn_split_mu);
    if (g_attn_split_cap >= need_entries) {
        pthread_mutex_unlock(&g_attn_split_mu);
        return true;
    }
    constexpr size_t kDefaultEntries = 8u * 32u * 16u; // covers ncols<=8, n_head<=32, n_splits<=16
    const size_t new_cap = (need_entries > kDefaultEntries) ? need_entries : kDefaultEntries;
    const size_t o_off   = ((2u * new_cap + 63u) & ~(size_t)63u);
    const size_t bytes   = (o_off + new_cap * 128u) * sizeof(float);

    void *new_buf = nullptr;
    cudaError_t err = cudaMalloc(&new_buf, bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        pthread_mutex_unlock(&g_attn_split_mu);
        return false;
    }
    if (g_attn_split_buf) {
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(g_attn_split_buf));
    }
    g_attn_split_buf = new_buf;
    g_attn_split_m   = (float *)new_buf;
    g_attn_split_l   = (float *)new_buf + new_cap;
    g_attn_split_o   = (float *)new_buf + o_off;
    g_attn_split_cap = new_cap;
    pthread_mutex_unlock(&g_attn_split_mu);
    return true;
}

static void inkling2_attn_init_default_split_buf(cudaStream_t s) {
    if (!inkling2_split_attn_enabled()) return;
    if (g_attn_split_cap >= 8u * 32u * 16u) return;
    (void)inkling2_attn_split_buf_ensure(8u * 32u * 16u, s);
}

// Compute static (graph-safe) split count tuned to 40 SMs (RTX 3070).
// When known_kv_len > 0 (non-dev host-pos path), clamps splits by actual kv length.
static int inkling2_attn_compute_splits(int n_head_kv, int kv_cap, int is_swa, int ncols, int known_kv_len) {
    const int target_ctas = (!is_swa && ncols <= 4) ? 120 : 80;
    int n_splits = (target_ctas + n_head_kv - 1) / n_head_kv;
    if (n_splits < 4)  n_splits = 4;
    if (n_splits > 16) n_splits = 16;
    const int cap_bound = (known_kv_len > 0) ? ((known_kv_len + 63) / 64) : ((kv_cap + 63) / 64);
    if (cap_bound >= 1 && n_splits > cap_bound) {
        n_splits = cap_bound;
    }
    if (n_splits < 1) n_splits = 1;
    return n_splits;
}

template <int GQA_G, int NCOLS, bool KV_PREWRITTEN, int KVF = INKLING2_KV_F16>
__launch_bounds__(128, 2)
__global__ void inkling2_attn_split_gqa_kernel(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ r,
        const float * __restrict__ rel_bias,
        const float * __restrict__ sinks,
        const void * __restrict__ k_cache,
        const void * __restrict__ v_cache,
        const void * __restrict__ k_scale,
        const void * __restrict__ v_scale,
        float * __restrict__ part_m,
        float * __restrict__ part_l,
        float * __restrict__ part_o,
        int n_head,
        int n_head_kv,
        int n_rel,
        int n_extent,
        int kv_cap,
        int is_swa,
        int pos0_val,
        const int * __restrict__ d_pos0) {
    constexpr int HD = 128;
    constexpr int NW = 4;

    const int kv_h     = blockIdx.x;
    const int sp       = blockIdx.y;
    const int n_splits = gridDim.y;
    if (kv_h >= n_head_kv || sp >= n_splits) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    const int pos0       = d_pos0 ? *d_pos0 : pos0_val;
    const int min_start  = (is_swa && pos0 >= kv_cap) ? (pos0 - kv_cap + 1) : 0;
    const int max_kv_len = max(0, (pos0 + NCOLS) - min_start);

    const int per_sp   = (max_kv_len + n_splits - 1) / n_splits;
    const int step_beg = sp * per_sp;
    const int step_end = min(max_kv_len, step_beg + per_sp);

    if (step_beg >= step_end && sp > 0) {
        if (warp < GQA_G) {
            const int h = kv_h * GQA_G + warp;
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                const size_t idx_sp = ((size_t)c * n_head + h) * n_splits + sp;
                if (lane == 0) {
                    part_m[idx_sp] = -INFINITY;
                    part_l[idx_sp] = 0.0f;
                }
                *(float4 *)(part_o + idx_sp * HD + lane * 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    const float inv_sqrt_d = 1.0f / sqrtf((float)HD);
    const __half *k_base = (const __half *)k_cache + (size_t)kv_h * kv_cap * HD;
    const __half *v_base = (const __half *)v_cache + (size_t)kv_h * kv_cap * HD;
    const int8_t *k_base_q8 = (const int8_t *)k_cache + (size_t)kv_h * kv_cap * HD;
    const __half *ks_base   = (const __half *)k_scale + (size_t)kv_h * kv_cap;
    const int8_t *v_base_q8 = (const int8_t *)v_cache + (size_t)kv_h * kv_cap * HD;
    const uint8_t *v_base_q4 = (const uint8_t *)v_cache + (size_t)kv_h * kv_cap * 64u;
    const __half *vs_base   = (const __half *)v_scale + (size_t)kv_h * kv_cap * ((KVF == INKLING2_KV_K8V4) ? 4u : 1u);
    const bool kv_cache_aligned = (KVF == INKLING2_KV_F16) && ((((uintptr_t)k_base | (uintptr_t)v_base) & 7u) == 0);

    __shared__ __align__(16) union {
        float q[NCOLS][GQA_G][HD];
        float o[GQA_G][NW][HD];
    } s_buf;
    __shared__ float s_R[NCOLS > 1 ? NCOLS : 1][GQA_G][32];
    __shared__ float s_sink[NCOLS > 1 ? NCOLS : 1][GQA_G];
    __shared__ float s_m[GQA_G][NW];
    __shared__ float s_l[GQA_G][NW];

    float4 q_reg[GQA_G];
    float  r_reg[GQA_G];
    float  sink_reg[GQA_G];

    if constexpr (NCOLS == 1) {
#pragma unroll
        for (int g = 0; g < GQA_G; ++g) {
            const int h = kv_h * GQA_G + g;
            const float *qp = q + (size_t)h * HD + lane * 4;
            q_reg[g] = (((uintptr_t)qp & 15u) == 0)
                       ? *(const float4 *)qp
                       : make_float4(qp[0], qp[1], qp[2], qp[3]);
            if constexpr (KVF != INKLING2_KV_F16) {
                wht128_warp_f4(q_reg[g].x, q_reg[g].y, q_reg[g].z, q_reg[g].w);
            }
            r_reg[g]    = (lane < n_rel) ? r[(size_t)h * n_rel + lane] : 0.0f;
            sink_reg[g] = sinks[h];
        }
    } else {
        const int total_q4 = NCOLS * GQA_G * 32;
        for (int idx = tid; idx < total_q4; idx += NW * 32) {
            const int c   = idx / (GQA_G * 32);
            const int rem = idx % (GQA_G * 32);
            const int g   = rem >> 5;
            const int l   = rem & 31;
            const int h   = kv_h * GQA_G + g;
            const float *qp = q + ((size_t)c * n_head + h) * HD + l * 4;
            float4 qv = (((uintptr_t)qp & 15u) == 0)
                        ? *(const float4 *)qp
                        : make_float4(qp[0], qp[1], qp[2], qp[3]);
            if constexpr (KVF != INKLING2_KV_F16) {
                wht128_warp_f4(qv.x, qv.y, qv.z, qv.w);
            }
            ((float4 *)s_buf.q[c][g])[l] = qv;
            s_R[c][g][l] = (l < n_rel) ? r[((size_t)c * n_head + h) * n_rel + l] : 0.0f;
        }
        for (int idx = tid; idx < NCOLS * GQA_G; idx += NW * 32) {
            const int c = idx / GQA_G;
            const int g = idx % GQA_G;
            const int h = kv_h * GQA_G + g;
            s_sink[c][g] = sinks[(size_t)c * n_head + h];
        }
        __syncthreads();
    }

    float m_w[NCOLS][GQA_G];
    float l_w[NCOLS][GQA_G];
    float o0[NCOLS][GQA_G], o1[NCOLS][GQA_G], o2[NCOLS][GQA_G], o3[NCOLS][GQA_G];

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        const bool has_sink = (sp == 0 && warp == 0);
#pragma unroll
        for (int g = 0; g < GQA_G; ++g) {
            m_w[c][g] = has_sink ? 0.0f : -INFINITY;
            l_w[c][g] = has_sink ? 1.0f : 0.0f;
            o0[c][g]  = 0.0f;
            o1[c][g]  = 0.0f;
            o2[c][g]  = 0.0f;
            o3[c][g]  = 0.0f;
        }
    }

    const bool kv_in_aligned = (!KV_PREWRITTEN) && ((((uintptr_t)k | (uintptr_t)v) & 15u) == 0);

    for (int step = step_beg + warp; step < step_end; step += NW) {
        const int kv_pos = min_start + step;
        float k0, k1, k2, k3;
        float v0, v1, v2, v3;

        if (KV_PREWRITTEN || kv_pos < pos0) {
            const int read_idx = is_swa ? (kv_pos % kv_cap) : kv_pos;
            if constexpr (KVF == INKLING2_KV_F16) {
                const size_t off   = (size_t)read_idx * HD + lane * 4;
                if (kv_cache_aligned) {
                    union { uint2 u; __half2 h[2]; } uk, uv;
                    uk.u = *(const uint2 *)(k_base + off);
                    uv.u = *(const uint2 *)(v_base + off);
                    const float2 kf0 = __half22float2(uk.h[0]);
                    const float2 kf1 = __half22float2(uk.h[1]);
                    const float2 vf0 = __half22float2(uv.h[0]);
                    const float2 vf1 = __half22float2(uv.h[1]);
                    k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
                    v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
                } else {
                    k0 = __half2float(k_base[off + 0]);
                    k1 = __half2float(k_base[off + 1]);
                    k2 = __half2float(k_base[off + 2]);
                    k3 = __half2float(k_base[off + 3]);
                    v0 = __half2float(v_base[off + 0]);
                    v1 = __half2float(v_base[off + 1]);
                    v2 = __half2float(v_base[off + 2]);
                    v3 = __half2float(v_base[off + 3]);
                }
            } else {
                kvq_read_q8_f4(k_base_q8 + (size_t)read_idx * HD, ks_base + read_idx, k0, k1, k2, k3);
                if constexpr (KVF == INKLING2_KV_Q8) {
                    kvq_read_q8_f4(v_base_q8 + (size_t)read_idx * HD, vs_base + read_idx, v0, v1, v2, v3);
                } else {
                    kvq_read_q4_f4(v_base_q4 + (size_t)read_idx * 64u, vs_base + (size_t)read_idx * 4u, v0, v1, v2, v3);
                }
            }
        } else {
            const int src_c     = kv_pos - pos0;
            const size_t kv_off = ((size_t)src_c * n_head_kv + kv_h) * HD + lane * 4;
            if (kv_in_aligned) {
                const float4 kf = *(const float4 *)(k + kv_off);
                const float4 vf = *(const float4 *)(v + kv_off);
                k0 = __half2float(__float2half(kf.x));
                k1 = __half2float(__float2half(kf.y));
                k2 = __half2float(__float2half(kf.z));
                k3 = __half2float(__float2half(kf.w));
                v0 = __half2float(__float2half(vf.x));
                v1 = __half2float(__float2half(vf.y));
                v2 = __half2float(__float2half(vf.z));
                v3 = __half2float(__float2half(vf.w));
            } else {
                k0 = __half2float(__float2half(k[kv_off + 0]));
                k1 = __half2float(__float2half(k[kv_off + 1]));
                k2 = __half2float(__float2half(k[kv_off + 2]));
                k3 = __half2float(__float2half(k[kv_off + 3]));
                v0 = __half2float(__float2half(v[kv_off + 0]));
                v1 = __half2float(__float2half(v[kv_off + 1]));
                v2 = __half2float(__float2half(v[kv_off + 2]));
                v3 = __half2float(__float2half(v[kv_off + 3]));
            }
        }

#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const int pos_c   = pos0 + c;
            const int start_c = (is_swa && pos_c >= kv_cap) ? (pos_c - kv_cap + 1) : 0;
            if (NCOLS == 1 || (kv_pos >= start_c && kv_pos <= pos_c)) {
                const int dist    = pos_c - kv_pos;
                const bool use_rb = (dist < n_extent && lane < n_rel);
                const float rb_w  = use_rb ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;

#pragma unroll
                for (int g = 0; g < GQA_G; ++g) {
                    const float4 q4 = (NCOLS == 1) ? q_reg[g] : ((const float4 *)s_buf.q[c][g])[lane];
                    float kq_dot = q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3;
                    kq_dot = warp_reduce_sum_f(kq_dot);

                    const float r_val = (NCOLS == 1) ? r_reg[g] : s_R[c][g][lane];
                    float rb = use_rb ? (rb_w * r_val) : 0.0f;
                    rb = warp_reduce_sum_f(rb);

                    const float sink_val = (NCOLS == 1) ? sink_reg[g] : s_sink[c][g];
                    const float score    = kq_dot * inv_sqrt_d + rb - sink_val;
                    const float m_next   = fmaxf(m_w[c][g], score);
                    const float alpha    = (l_w[c][g] > 0.0f) ? expf(m_w[c][g] - m_next) : 0.0f;
                    const float beta     = expf(score - m_next);

                    l_w[c][g] = fmaf(l_w[c][g], alpha, beta);
                    o0[c][g]  = fmaf(o0[c][g], alpha, __fmul_rn(beta, v0));
                    o1[c][g]  = fmaf(o1[c][g], alpha, __fmul_rn(beta, v1));
                    o2[c][g]  = fmaf(o2[c][g], alpha, __fmul_rn(beta, v2));
                    o3[c][g]  = fmaf(o3[c][g], alpha, __fmul_rn(beta, v3));
                    m_w[c][g] = m_next;
                }
            }
        }
    }

    if constexpr (NCOLS > 1) {
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
#pragma unroll
        for (int g = 0; g < GQA_G; ++g) {
            if (lane == 0) {
                s_m[g][warp] = m_w[c][g];
                s_l[g][warp] = l_w[c][g];
            }
            ((float4 *)s_buf.o[g][warp])[lane] = make_float4(o0[c][g], o1[c][g], o2[c][g], o3[c][g]);
        }
        __syncthreads();

        if (warp < GQA_G) {
            const int g = warp;
            const int h = kv_h * GQA_G + g;
            float m_glob = -INFINITY;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (s_l[g][w] > 0.0f && s_m[g][w] > m_glob) {
                    m_glob = s_m[g][w];
                }
            }
            float l_glob = 0.0f;
            float4 o_glob = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (s_l[g][w] > 0.0f) {
                    const float sc = expf(s_m[g][w] - m_glob);
                    l_glob += s_l[g][w] * sc;
                    const float4 ow = ((const float4 *)s_buf.o[g][w])[lane];
                    o_glob.x += ow.x * sc;
                    o_glob.y += ow.y * sc;
                    o_glob.z += ow.z * sc;
                    o_glob.w += ow.w * sc;
                }
            }
            const size_t idx_sp = ((size_t)c * n_head + h) * n_splits + sp;
            if (lane == 0) {
                part_m[idx_sp] = m_glob;
                part_l[idx_sp] = l_glob;
            }
            *(float4 *)(part_o + idx_sp * HD + lane * 4) = o_glob;
        }
        if (c + 1 < NCOLS) {
            __syncthreads();
        }
    }
}

template <int KVF = INKLING2_KV_F16>
__global__ void inkling2_attn_split_join_kernel(
        const float * __restrict__ part_m,
        const float * __restrict__ part_l,
        const float * __restrict__ part_o,
        const float * __restrict__ gate,
        float * __restrict__ out,
        int n_head,
        int n_splits,
        int ncols) {
    constexpr int HD = 128;
    const int h   = blockIdx.x;
    const int c   = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    if (h >= n_head || c >= ncols || tid >= HD) return;

    const size_t base_sp = ((size_t)c * n_head + h) * n_splits;
    float m_glob = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float lsp = part_l[base_sp + sp];
        const float msp = part_m[base_sp + sp];
        if (lsp > 0.0f && msp > m_glob) {
            m_glob = msp;
        }
    }

    if constexpr (KVF == INKLING2_KV_F16) {
        float l_glob = 0.0f;
        float o_glob = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            const float lsp = part_l[base_sp + sp];
            if (lsp > 0.0f) {
                const float sc = expf(part_m[base_sp + sp] - m_glob);
                l_glob += lsp * sc;
                o_glob += part_o[(base_sp + sp) * HD + tid] * sc;
            }
        }
        const float out_val = (l_glob > 0.0f) ? (o_glob / l_glob) : 0.0f;
        const size_t idx    = ((size_t)c * n_head + h) * HD + tid;
        const float g_val   = 1.0f / (1.0f + expf(-gate[idx]));
        out[idx] = out_val * g_val;
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (warp == 0) {
            float l_glob = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int sp = 0; sp < n_splits; ++sp) {
                const float lsp = part_l[base_sp + sp];
                if (lsp > 0.0f) {
                    const float sc = expf(part_m[base_sp + sp] - m_glob);
                    l_glob += lsp * sc;
                    const float4 ow = *(const float4 *)(part_o + (base_sp + sp) * HD + lane * 4);
                    o0 += ow.x * sc; o1 += ow.y * sc; o2 += ow.z * sc; o3 += ow.w * sc;
                }
            }
            const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
            o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
            wht128_warp_f4(o0, o1, o2, o3);
            const size_t base_idx = ((size_t)c * n_head + h) * HD + lane * 4;
            const float4 gf = *(const float4 *)(gate + base_idx);
            float4 res;
            res.x = o0 * (1.0f / (1.0f + expf(-gf.x)));
            res.y = o1 * (1.0f / (1.0f + expf(-gf.y)));
            res.z = o2 * (1.0f / (1.0f + expf(-gf.z)));
            res.w = o3 * (1.0f / (1.0f + expf(-gf.w)));
            *(float4 *)(out + base_idx) = res;
        }
    }
}

template <int NCOLS, bool KV_PREWRITTEN, int KVF = INKLING2_KV_F16>
static bool inkling2_attn_try_launch_split_gqa(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        const void *d_k_cache,
        const void *d_v_cache,
        const void *d_k_scale,
        const void *d_v_scale,
        float       *d_out,
        int          n_head,
        int          n_head_kv,
        int          n_rel,
        int          n_extent,
        int          kv_cap,
        int          is_swa,
        int          pos0_val,
        const int   *d_pos0) {
    if (!inkling2_split_attn_enabled()) return false;
    if (n_head_kv <= 0 || (n_head % n_head_kv) != 0) return false;
    if ((n_head / n_head_kv) != 3) return false;

    int known_kv_len = 0;
    if (!d_pos0) {
        const int min_start = (is_swa && pos0_val >= kv_cap) ? (pos0_val - kv_cap + 1) : 0;
        known_kv_len = (pos0_val + NCOLS) - min_start;
        if (known_kv_len < 1) known_kv_len = 1;
    }
    const int n_splits = inkling2_attn_compute_splits(n_head_kv, kv_cap, is_swa, NCOLS, known_kv_len);
    const size_t need_entries = (size_t)NCOLS * n_head * n_splits;
    if (!inkling2_attn_split_buf_ensure(need_entries, g_stream)) {
        return false;
    }

    dim3 grid_split((unsigned)n_head_kv, (unsigned)n_splits, 1);
    inkling2_attn_split_gqa_kernel<3, NCOLS, KV_PREWRITTEN, KVF><<<grid_split, 128, 0, g_stream>>>(
        d_q, d_k, d_v, d_r, d_rel_bias, d_sinks,
        d_k_cache, d_v_cache, d_k_scale, d_v_scale,
        g_attn_split_m, g_attn_split_l, g_attn_split_o,
        n_head, n_head_kv, n_rel, n_extent, kv_cap, is_swa, pos0_val, d_pos0);
    CUDA_CHECK_LAST();

    dim3 grid_join((unsigned)n_head, (unsigned)NCOLS, 1);
    inkling2_attn_split_join_kernel<KVF><<<grid_join, (KVF == INKLING2_KV_F16) ? 128 : 32, 0, g_stream>>>(
        g_attn_split_m, g_attn_split_l, g_attn_split_o,
        d_gate, d_out, n_head, n_splits, NCOLS);
    CUDA_CHECK_LAST();
    return true;
}

template <int KVF>
static void inkling2_attn_launch_typed(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        void        *d_k_cache_slot,
        void        *d_v_cache_slot,
        void        *d_k_scale,
        void        *d_v_scale,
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
    if constexpr (KVF == INKLING2_KV_F16) {
        inkling2_kv_write_f16_kernel<<<n_head_kv, head_dim, 0, g_stream>>>(
            d_k, d_v, (__half *)d_k_cache_slot, (__half *)d_v_cache_slot,
            n_head_kv, head_dim, kv_cap, is_swa, pos_val, d_pos);
    } else {
        inkling2_kv_write_q_kernel<KVF><<<n_head_kv, 32, 0, g_stream>>>(
            d_k, d_v, d_k_cache_slot, d_v_cache_slot, d_k_scale, d_v_scale,
            n_head_kv, kv_cap, is_swa, pos_val, d_pos, 1);
    }
    CUDA_CHECK_LAST();

    if (inkling2_attn_try_launch_split_gqa<1, true, KVF>(
            d_q, nullptr, nullptr, d_r, d_rel_bias, d_sinks, d_gate,
            d_k_cache_slot, d_v_cache_slot, d_k_scale, d_v_scale,
            d_out, n_head, n_head_kv, n_rel, n_extent, kv_cap, is_swa, pos_val, d_pos)) {
        return;
    }

    inkling2_attn_decode_f16_kernel<KVF><<<n_head, 256, 0, g_stream>>>(
        d_q, d_r, d_rel_bias, d_sinks, d_gate,
        d_k_cache_slot, d_v_cache_slot, d_k_scale, d_v_scale,
        d_out, n_head, n_head_kv, n_rel, n_extent, kv_cap, is_swa, pos_val, d_pos);
    CUDA_CHECK_LAST();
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
        void        *d_k_scale,
        void        *d_v_scale,
        int          kv_type,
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
    const int eff = is_swa ? INKLING2_KV_F16 : kv_type;
    if (eff == INKLING2_KV_Q8) {
        inkling2_attn_launch_typed<INKLING2_KV_Q8>(
            d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
            d_k_cache_slot, d_v_cache_slot, d_k_scale, d_v_scale,
            d_out, n_head, n_head_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, pos_val, d_pos);
    } else if (eff == INKLING2_KV_K8V4) {
        inkling2_attn_launch_typed<INKLING2_KV_K8V4>(
            d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
            d_k_cache_slot, d_v_cache_slot, d_k_scale, d_v_scale,
            d_out, n_head, n_head_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, pos_val, d_pos);
    } else {
        inkling2_attn_launch_typed<INKLING2_KV_F16>(
            d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
            d_k_cache_slot, d_v_cache_slot, nullptr, nullptr,
            d_out, n_head, n_head_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, pos_val, d_pos);
    }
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
        d_k_cache_slot, d_v_cache_slot, nullptr, nullptr, INKLING2_KV_F16, d_out,
        n_head, n_head_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, pos, nullptr);
}

void inkling2_attn_f32_dev_kv(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        void        *d_k_cache,
        void        *d_v_cache,
        void        *d_k_scale,
        void        *d_v_scale,
        int          kv_type,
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
        d_k_cache, d_v_cache, d_k_scale, d_v_scale, kv_type, d_out,
        n_head, n_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, 0, d_pos);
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
        d_k_cache, d_v_cache, nullptr, nullptr, INKLING2_KV_F16, d_out,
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

template <int ROWS_PER_BLOCK, bool IS_NVFP4, bool L2_EVICT>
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
        g_dot = nvfp4_row_dot_warp<L2_EVICT>(base + (size_t)row * nblk, x, nblk, lane);
        u_dot = nvfp4_row_dot_warp<L2_EVICT>(base + (size_t)(ffn_dim + row) * nblk, x, nblk, lane);
    } else {
        const int nblk = n_embd / QK8_0;
        const block_q8_0 *base = (const block_q8_0 *)args.d_gu[k];
        const block_q8_0 *rg = base + (size_t)row * nblk;
        const block_q8_0 *ru = base + (size_t)(ffn_dim + row) * nblk;
        float sg = 0.0f, su = 0.0f;
        for (int b = 0; b < nblk; ++b) {
            const float xv = x[b * QK8_0 + lane];
            const float dg = half_bits_to_f32(ldg_weight_u16<L2_EVICT>(&rg[b].d));
            const float du = half_bits_to_f32(ldg_weight_u16<L2_EVICT>(&ru[b].d));
            const int8_t qg = (int8_t)ldg_weight_u8<L2_EVICT>((const uint8_t *)&rg[b].qs[lane]);
            const int8_t qu = (int8_t)ldg_weight_u8<L2_EVICT>((const uint8_t *)&ru[b].qs[lane]);
            sg = fmaf(dg * (float)qg, xv, sg);
            su = fmaf(du * (float)qu, xv, su);
        }
        g_dot = warp_reduce_sum_f(sg);
        u_dot = warp_reduce_sum_f(su);
    }

    if (lane == 0) {
        act_out[(size_t)k * ffn_dim + row] = situ_act(g_dot * sc, u_dot * sc, situ_beta, situ_linear_beta);
    }
}

template <int ROWS_PER_BLOCK, bool IS_NVFP4, bool L2_EVICT>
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
            dot = nvfp4_row_dot_warp<L2_EVICT>(rw, ak, nblk, lane);
        } else {
            const int nblk = ffn_dim / QK8_0;
            const block_q8_0 *rw = (const block_q8_0 *)args.d_down[k] + (size_t)row * nblk;
            float s = 0.0f;
            for (int b = 0; b < nblk; ++b) {
                const float d = half_bits_to_f32(ldg_weight_u16<L2_EVICT>(&rw[b].d));
                const int8_t qv = (int8_t)ldg_weight_u8<L2_EVICT>((const uint8_t *)&rw[b].qs[lane]);
                s = fmaf(d * (float)qv, ak[b * QK8_0 + lane], s);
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
    const int evict = l2_evict_enabled();

    if (exps_type == INKLING2_GGML_TYPE_NVFP4) {
        if (evict) {
            inkling2_hit_gate_up_situ_kernel<RPB, true, true><<<grid_gu, block, 0, g_stream>>>(
                args, d_x, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_hit_down_sum_kernel<RPB, true, true><<<grid_dn, block, 0, g_stream>>>(
                args, d_act_scratch, d_out, ffn_dim, n_embd);
        } else {
            inkling2_hit_gate_up_situ_kernel<RPB, true, false><<<grid_gu, block, 0, g_stream>>>(
                args, d_x, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_hit_down_sum_kernel<RPB, true, false><<<grid_dn, block, 0, g_stream>>>(
                args, d_act_scratch, d_out, ffn_dim, n_embd);
        }
        CUDA_CHECK_LAST();
    } else {
        if (evict) {
            inkling2_hit_gate_up_situ_kernel<RPB, false, true><<<grid_gu, block, 0, g_stream>>>(
                args, d_x, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_hit_down_sum_kernel<RPB, false, true><<<grid_dn, block, 0, g_stream>>>(
                args, d_act_scratch, d_out, ffn_dim, n_embd);
        } else {
            inkling2_hit_gate_up_situ_kernel<RPB, false, false><<<grid_gu, block, 0, g_stream>>>(
                args, d_x, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_hit_down_sum_kernel<RPB, false, false><<<grid_dn, block, 0, g_stream>>>(
                args, d_act_scratch, d_out, ffn_dim, n_embd);
        }
        CUDA_CHECK_LAST();
    }
}

template <int ROWS_PER_BLOCK, bool IS_NVFP4, bool L2_EVICT>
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
            g_dot += vec_dot_nvfp4_q8_1_c<L2_EVICT>(rg + kbx, xk, kqs);
            u_dot += vec_dot_nvfp4_q8_1_c<L2_EVICT>(ru + kbx, xk, kqs);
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
            g_dot += vec_dot_q8_0_q8_1_c<L2_EVICT>(rg + kbx, xk, kqs);
            u_dot += vec_dot_q8_0_q8_1_c<L2_EVICT>(ru + kbx, xk, kqs);
        }
    }
    g_dot = warp_reduce_sum_f(g_dot);
    u_dot = warp_reduce_sum_f(u_dot);

    if (lane == 0) {
        act_out[(size_t)k * ffn_dim + row] = situ_act(g_dot * sc, u_dot * sc, situ_beta, situ_linear_beta);
    }
}

template <int ROWS_PER_BLOCK, bool IS_NVFP4, bool L2_EVICT>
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
            dot = nvfp4_row_dot_q8_1_warp<L2_EVICT>(rw, ak, nblk, lane);
        } else {
            const int nblk = ffn_dim / QK8_0;
            const block_q8_0 *rw = (const block_q8_0 *)args.d_down[k] + (size_t)row * nblk;
            constexpr int vdr = INKLING2_VDR_Q8_0_Q8_1;
            constexpr int tpsb = INKLING2_QI8_0 / vdr;
            constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI8_0;
            const int kqs = vdr * (lane % tpsb);
            for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
                dot += vec_dot_q8_0_q8_1_c<L2_EVICT>(rw + kbx, ak + kbx, kqs);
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
    const int evict = l2_evict_enabled();

    if (exps_type == INKLING2_GGML_TYPE_NVFP4) {
        if (evict) {
            inkling2_hit_gate_up_situ_q8_1_kernel<RPB, true, true><<<grid_gu, block, 0, g_stream>>>(
                args, (const inkling2_block_q8_1 *)d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_quantize_q8_1(d_act_scratch, d_act_q8_scratch, n_hits * ffn_dim);
            inkling2_hit_down_sum_q8_1_kernel<RPB, true, true><<<grid_dn, block, 0, g_stream>>>(
                args, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_out, ffn_dim, n_embd);
        } else {
            inkling2_hit_gate_up_situ_q8_1_kernel<RPB, true, false><<<grid_gu, block, 0, g_stream>>>(
                args, (const inkling2_block_q8_1 *)d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_quantize_q8_1(d_act_scratch, d_act_q8_scratch, n_hits * ffn_dim);
            inkling2_hit_down_sum_q8_1_kernel<RPB, true, false><<<grid_dn, block, 0, g_stream>>>(
                args, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_out, ffn_dim, n_embd);
        }
        CUDA_CHECK_LAST();
    } else {
        if (evict) {
            inkling2_hit_gate_up_situ_q8_1_kernel<RPB, false, true><<<grid_gu, block, 0, g_stream>>>(
                args, (const inkling2_block_q8_1 *)d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_quantize_q8_1(d_act_scratch, d_act_q8_scratch, n_hits * ffn_dim);
            inkling2_hit_down_sum_q8_1_kernel<RPB, false, true><<<grid_dn, block, 0, g_stream>>>(
                args, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_out, ffn_dim, n_embd);
        } else {
            inkling2_hit_gate_up_situ_q8_1_kernel<RPB, false, false><<<grid_gu, block, 0, g_stream>>>(
                args, (const inkling2_block_q8_1 *)d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_quantize_q8_1(d_act_scratch, d_act_q8_scratch, n_hits * ffn_dim);
            inkling2_hit_down_sum_q8_1_kernel<RPB, false, false><<<grid_dn, block, 0, g_stream>>>(
                args, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_out, ffn_dim, n_embd);
        }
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
// H80: Fused MoE epilogue (GPU + optional CPU add -> post-ShortConv -> residual add)
// -----------------------------------------------------------------------------
__global__ void inkling2_moe_epilogue_kernel(
        const float * __restrict__ moe_out,
        const float * __restrict__ cpu_out,
        const int   * __restrict__ d_has_cpu,
        const float * __restrict__ ffn_inp,
        const float * __restrict__ conv_w,
        float * __restrict__ conv_state,
        float * __restrict__ cur_out,
        int n_embd,
        int n_conv,
        float scale) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_embd) return;

    const int has_cpu = (d_has_cpu && *d_has_cpu != 0);
    float xt = moe_out[c];
    if (has_cpu) {
        xt = __fadd_rn(xt, cpu_out[c]);
    }

    const int n_past = n_conv - 1;
    float *sc = conv_state + (size_t)c * n_past;
    const float *wc = conv_w + (size_t)c * n_conv;

    float conv_sum;
    if (n_conv == 4) {
        const float x0 = sc[0];
        const float x1 = sc[1];
        const float x2 = sc[2];
        sc[0] = x1;
        sc[1] = x2;
        sc[2] = xt;
        conv_sum = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + xt * wc[3];
    } else {
        float hist[8];
        for (int j = 0; j < n_past && j < 8; ++j) hist[j] = sc[j];
        conv_sum = xt * wc[n_conv - 1];
        for (int j = 0; j < n_past; ++j) {
            conv_sum += hist[j] * wc[j];
        }
        for (int j = 0; j < n_past - 1; ++j) sc[j] = hist[j + 1];
        if (n_past > 0) sc[n_past - 1] = xt;
    }

    const float conv_out = __fmul_rn(xt + conv_sum, scale);
    cur_out[c] = __fadd_rn(ffn_inp[c], conv_out);
}

__global__ void inkling2_moe_epilogue_ncols_kernel(
        const float * __restrict__ moe_out,
        const float * __restrict__ cpu_out,
        const int   * __restrict__ d_has_cpu,
        const float * __restrict__ ffn_inp,
        const float * __restrict__ conv_w,
        float * __restrict__ conv_state,
        float * __restrict__ state_snaps,
        size_t snap_col_stride,
        float * __restrict__ cur_out,
        int n_embd,
        int n_conv,
        float scale,
        int ncols) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= n_embd) return;

    const int has_cpu = (d_has_cpu && *d_has_cpu != 0);
    const int n_past = n_conv - 1;
    float *sc = conv_state + (size_t)ch * n_past;
    const float *wc = conv_w + (size_t)ch * n_conv;

    if (n_conv == 4) {
        float x0 = sc[0];
        float x1 = sc[1];
        float x2 = sc[2];
        const float w0 = wc[0];
        const float w1 = wc[1];
        const float w2 = wc[2];
        const float w3 = wc[3];

        for (int c = 0; c < ncols; ++c) {
            const size_t ch_off = (size_t)c * n_embd + ch;
            float xt = moe_out[ch_off];
            if (has_cpu) {
                xt = __fadd_rn(xt, cpu_out[ch_off]);
            }
            const float conv_sum = x0 * w0 + x1 * w1 + x2 * w2 + xt * w3;
            x0 = x1;
            x1 = x2;
            x2 = xt;
            if (state_snaps) {
                float *sn = state_snaps + (size_t)c * snap_col_stride + (size_t)ch * 3;
                sn[0] = x0;
                sn[1] = x1;
                sn[2] = x2;
            }
            const float conv_out = __fmul_rn(xt + conv_sum, scale);
            cur_out[ch_off] = __fadd_rn(ffn_inp[ch_off], conv_out);
        }
        sc[0] = x0;
        sc[1] = x1;
        sc[2] = x2;
    } else {
        float hist[8];
        for (int j = 0; j < n_past && j < 8; ++j) hist[j] = sc[j];
        for (int c = 0; c < ncols; ++c) {
            const size_t ch_off = (size_t)c * n_embd + ch;
            float xt = moe_out[ch_off];
            if (has_cpu) {
                xt = __fadd_rn(xt, cpu_out[ch_off]);
            }
            float conv_sum = xt * wc[n_conv - 1];
            for (int j = 0; j < n_past; ++j) {
                conv_sum += hist[j] * wc[j];
            }
            for (int j = 0; j < n_past - 1; ++j) hist[j] = hist[j + 1];
            if (n_past > 0) hist[n_past - 1] = xt;
            if (state_snaps) {
                float *sn = state_snaps + (size_t)c * snap_col_stride + (size_t)ch * n_past;
                for (int j = 0; j < n_past; ++j) sn[j] = hist[j];
            }
            const float conv_out = __fmul_rn(xt + conv_sum, scale);
            cur_out[ch_off] = __fadd_rn(ffn_inp[ch_off], conv_out);
        }
        for (int j = 0; j < n_past; ++j) sc[j] = hist[j];
    }
}

void inkling2_moe_epilogue_f32(
        const float *d_moe_out,
        const float *d_cpu_out,
        const int   *d_has_cpu,
        const float *d_ffn_inp,
        const float *d_conv_w,
        float       *d_conv_state,
        float       *d_cur_out,
        int          n_embd,
        int          n_conv) {
    if (n_embd <= 0) return;
    if (n_conv < 1 || n_conv > 9) {
        fprintf(stderr, "[INKLING2 GPU] moe_epilogue_f32: unsupported n_conv=%d\n", n_conv);
        abort();
    }
    const float scale = 1.0f / sqrtf((float)(n_conv + 1));
    const int threads = 256;
    const int blocks  = (n_embd + threads - 1) / threads;
    inkling2_moe_epilogue_kernel<<<blocks, threads, 0, g_stream>>>(
        d_moe_out, d_cpu_out, d_has_cpu, d_ffn_inp, d_conv_w,
        d_conv_state, d_cur_out, n_embd, n_conv, scale);
    CUDA_CHECK_LAST();
}

void inkling2_moe_epilogue_f32_ncols(
        const float *d_moe_out,
        const float *d_cpu_out,
        const int   *d_has_cpu,
        const float *d_ffn_inp,
        const float *d_conv_w,
        float       *d_conv_state,
        float       *d_state_snaps,
        size_t       snap_col_stride,
        float       *d_cur_out,
        int          n_embd,
        int          n_conv,
        int          ncols) {
    if (ncols <= 0 || n_embd <= 0) return;
    if (ncols == 1 && !d_state_snaps) {
        inkling2_moe_epilogue_f32(
            d_moe_out, d_cpu_out, d_has_cpu, d_ffn_inp, d_conv_w,
            d_conv_state, d_cur_out, n_embd, n_conv);
        return;
    }
    if (n_conv < 1 || n_conv > 9) {
        fprintf(stderr, "[INKLING2 GPU] moe_epilogue_f32_ncols: unsupported n_conv=%d\n", n_conv);
        abort();
    }
    const float scale = 1.0f / sqrtf((float)(n_conv + 1));
    const int threads = 256;
    const int blocks  = (n_embd + threads - 1) / threads;
    inkling2_moe_epilogue_ncols_kernel<<<blocks, threads, 0, g_stream>>>(
        d_moe_out, d_cpu_out, d_has_cpu, d_ffn_inp, d_conv_w,
        d_conv_state, d_state_snaps, snap_col_stride, d_cur_out,
        n_embd, n_conv, scale, ncols);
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

template <bool L2_EVICT>
static __device__ __forceinline__ q8_0_decoded_kqs_t load_q8_0_kqs(
        const block_q8_0 * __restrict__ bq8_0, int kqs) {
    q8_0_decoded_kqs_t out;
#pragma unroll
    for (int i = 0; i < INKLING2_VDR_Q8_0_Q8_1; ++i) {
        out.v[i] = get_int_b2_w<L2_EVICT>(bq8_0->qs, kqs + i);
    }
    out.dw = half_bits_to_f32(ldg_weight_u16<L2_EVICT>(&bq8_0->d));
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

template <int ROWS_PER_BLOCK, int NCOLS, bool L2_EVICT>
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
        const q8_0_decoded_kqs_t bw = load_q8_0_kqs<L2_EVICT>(rw + kbx, kqs);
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
        const block_q8_0 *w, const inkling2_block_q8_1 *x, float *y, int nblk, int out_dim, cudaStream_t stream) {
    const int evict = l2_evict_enabled();
    if (out_dim >= 65536) {
        constexpr int RPB = 8;
        dim3 block(32, RPB, 1);
        dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
        if (evict) {
            inkling2_mat_vec_q8_0_q8_1_ncols_kernel<RPB, NCOLS, true><<<grid, block, 0, stream>>>(
                w, x, y, nblk, out_dim);
        } else {
            inkling2_mat_vec_q8_0_q8_1_ncols_kernel<RPB, NCOLS, false><<<grid, block, 0, stream>>>(
                w, x, y, nblk, out_dim);
        }
    } else {
        constexpr int RPB = 4;
        dim3 block(32, RPB, 1);
        dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
        if (evict) {
            inkling2_mat_vec_q8_0_q8_1_ncols_kernel<RPB, NCOLS, true><<<grid, block, 0, stream>>>(
                w, x, y, nblk, out_dim);
        } else {
            inkling2_mat_vec_q8_0_q8_1_ncols_kernel<RPB, NCOLS, false><<<grid, block, 0, stream>>>(
                w, x, y, nblk, out_dim);
        }
    }
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// sm_86 INT8 Tensor Core mma.m16n8k32 Q8Planes kernel (ncols = 4..8)
// -----------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void q8p_mma_m16n8k32(
        int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
static __device__ __forceinline__ void q8p_cp_async16(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
static __device__ __forceinline__ void q8p_cp_async8(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
static __device__ __forceinline__ void q8p_ldsm_x4(
        uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}
static __device__ __forceinline__ void q8p_cp_commit(void) {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
static __device__ __forceinline__ void q8p_cp_wait(void) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

constexpr int kQ8pTcStride = 144; // 36 words -> bank-conflict-free 8-line ldmatrix & Q8_1 reads

template <int CT, int CG> constexpr int kQ8pTcStages = (CT * CG <= 2) ? 8 : 2;
template <int CT, int CG, int RW>
constexpr int kQ8pTcStageBytes = (8 * CT * CG + 16 * RW) * kQ8pTcStride + 16 * RW * 8;
template <int CT, int CG, int RW>
constexpr int kQ8pTcSmemBytes = kQ8pTcStages<CT, CG> * kQ8pTcStageBytes<CT, CG, RW> + 4 * (8 * CT * CG + 16 * RW) * 4;

template <int CT, int CG, int RW, int MT>
__launch_bounds__(32 * CG * RW / MT)
__global__ void inkling2_q8p_chain_tc_kernel(
        inkling2_q8_planes_t w,
        const inkling2_block_q8_1 * __restrict__ x,
        float * __restrict__ y,
        int n_in,
        int out_dim,
        int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NS   = kQ8pTcStages<CT, CG>;
    constexpr int ROWS = 16 * RW;
    constexpr int COLS = 8 * CT * CG;
    constexpr int SB   = kQ8pTcStageBytes<CT, CG, RW>;
    constexpr int NT   = 32 * CG * RW / MT;
    extern __shared__ __align__(128) uint8_t q8p_smem[];

    const int tid  = (int)threadIdx.x;
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int nb   = n_in / QK8_0;
    const int steps = nb / 4;
    const int c0   = (int)blockIdx.x * COLS;
    const int nc   = min(COLS, ncols - c0);
    const int row0 = (int)blockIdx.y * ROWS;
    const uint8_t *xb = reinterpret_cast<const uint8_t *>(x + (size_t)c0 * nb);

    __shared__ const int8_t *s_wrow[ROWS];
    for (int i = tid; i < ROWS; i += NT) {
        s_wrow[i] = w.codes + (size_t)min(row0 + i, out_dim - 1) * n_in;
    }
    __syncthreads();

    constexpr int AP  = (9 * COLS + NT - 1) / NT;
    constexpr int WPC = (8 * ROWS + NT - 1) / NT;
    int aoff[AP], adst[AP];
#pragma unroll
    for (int k = 0; k < AP; ++k) {
        const int i = tid + k * NT;
        const int c = i / 9;
        const int part = i - 9 * c;
        aoff[k] = (c < nc) ? (c * nb * 36 + part * 16) : -1;
        adst[k] = c * kQ8pTcStride + part * 16;
    }
    const half *const ssrc = w.scales + (size_t)min(row0 + tid, out_dim - 1) * nb;

    const auto request = [&](int st, int slot, bool acts) {
        uint8_t *sm = q8p_smem + slot * SB;
        if (acts) {
#pragma unroll
            for (int k = 0; k < AP; ++k) {
                if (aoff[k] >= 0) {
                    q8p_cp_async16(sm + adst[k], xb + aoff[k] + 144 * st);
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < WPC; ++k) {
                const int i = tid + k * NT;
                if ((8 * ROWS) % NT == 0 || i < 8 * ROWS) {
                    q8p_cp_async16(
                        sm + COLS * kQ8pTcStride + (i >> 3) * kQ8pTcStride + (i & 7) * 16,
                        s_wrow[i >> 3] + 128 * st + (i & 7) * 16);
                }
            }
            if (tid < ROWS) {
                q8p_cp_async8(sm + (COLS + ROWS) * kQ8pTcStride + tid * 8, ssrc + 4 * st);
            }
        }
    };

    for (int j = 0; j < NS && j < steps; ++j) {
        request(j, j, false);
    }
    for (int j = 0; j < NS; ++j) {
        if (j < steps) request(j, j, true);
        q8p_cp_commit();
    }

    const int rt = wp % (RW / MT);
    const int ch = wp / (RW / MT);
    float acc[4][MT][CT][4] = {};
    float *const dxf = reinterpret_cast<float *>(q8p_smem + NS * SB);
    float *const dwf = dxf + 4 * COLS;

    for (int st = 0; st < steps; ++st) {
        const uint8_t *sm = q8p_smem + (st % NS) * SB;
        q8p_cp_wait<NS - 1>();
        __syncthreads();

        const uint8_t *xs  = sm;
        const uint8_t *wsm = sm + COLS * kQ8pTcStride;
        const half    *scs = reinterpret_cast<const half *>(sm + (COLS + ROWS) * kQ8pTcStride);

        for (int i = tid; i < 4 * COLS; i += NT) {
            const int c  = i >> 2;
            const int kb = i & 3;
            dxf[kb * COLS + c] = __low2float(*reinterpret_cast<const half2 *>(xs + c * kQ8pTcStride + kb * 36));
        }
        for (int i = tid; i < 4 * ROWS; i += NT) {
            dwf[i] = __half2float(scs[i]);
        }
        __syncthreads();

        float4 sga[MT], sgb[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            sga[mi] = *reinterpret_cast<const float4 *>(dwf + (16 * (MT * rt + mi) + g) * 4);
            sgb[mi] = *reinterpret_cast<const float4 *>(dwf + (16 * (MT * rt + mi) + g + 8) * 4);
        }
        const uint8_t *wl = wsm + (16 * MT * rt + (lane & 7) + ((lane >> 3) & 1) * 8) * kQ8pTcStride + (lane >> 4) * 16;

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t a0[MT], a1[MT], a2[MT], a3[MT];
            float da[MT], db[MT];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                q8p_ldsm_x4(a0[mi], a1[mi], a2[mi], a3[mi], wl + mi * 16 * kQ8pTcStride + kb * 32);
                da[mi] = reinterpret_cast<const float *>(&sga[mi])[kb];
                db[mi] = reinterpret_cast<const float *>(&sgb[mi])[kb];
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int cb = 8 * CT * ch + 8 * ct;
                const uint8_t *xg = xs + (cb + g) * kQ8pTcStride + kb * 36 + 4 + 4 * t;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(xg);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(xg + 16);
                const float2   dx = *reinterpret_cast<const float2 *>(dxf + kb * COLS + cb + 2 * t);
                const float   dx0 = dx.x;
                const float   dx1 = dx.y;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    int d[4];
                    q8p_mma_m16n8k32(d, a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                    acc[kb][mi][ct][0] = fmaf(__fmul_rn(da[mi], dx0), float(d[0]), acc[kb][mi][ct][0]);
                    acc[kb][mi][ct][1] = fmaf(__fmul_rn(da[mi], dx1), float(d[1]), acc[kb][mi][ct][1]);
                    acc[kb][mi][ct][2] = fmaf(__fmul_rn(db[mi], dx0), float(d[2]), acc[kb][mi][ct][2]);
                    acc[kb][mi][ct][3] = fmaf(__fmul_rn(db[mi], dx1), float(d[3]), acc[kb][mi][ct][3]);
                }
            }
        }
        __syncthreads();
        if (st + NS < steps) {
            request(st + NS, st % NS, false);
            request(st + NS, st % NS, true);
        }
        q8p_cp_commit();
    }

#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = row0 + 16 * (MT * rt + mi) + g + 8 * (q >> 1);
                const int col = 8 * CT * ch + 8 * ct + 2 * t + (q & 1);
                if (row < out_dim && col < nc) {
                    y[(size_t)(c0 + col) * out_dim + row] = __fadd_rn(
                        __fadd_rn(acc[0][mi][ct][q], acc[1][mi][ct][q]),
                        __fadd_rn(acc[2][mi][ct][q], acc[3][mi][ct][q]));
                }
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    (void)w; (void)x; (void)y; (void)n_in; (void)out_dim; (void)ncols;
    __trap();
#endif
}

static void launch_q8p_q8_1_ncols(
        inkling2_q8_planes_t wp,
        const inkling2_block_q8_1 *x,
        float *y,
        int in_dim,
        int out_dim,
        int ncols,
        cudaStream_t stream) {
    const int nblk = in_dim / QK8_0;
    const bool aligned16 = (((uintptr_t)x & 15u) == 0u);
    if (ncols >= 4 && (in_dim % 128) == 0 && out_dim >= 16 && aligned16) {
        constexpr int CT = 1, CG = 1, RW = 2, MT = 1;
        constexpr int COLS = 8 * CT * CG;
        constexpr int ROWS = 16 * RW;
        constexpr int SMEM = kQ8pTcSmemBytes<CT, CG, RW>;
        dim3 grid((unsigned)((ncols + COLS - 1) / COLS), (unsigned)((out_dim + ROWS - 1) / ROWS), 1);
        dim3 block(32 * CG * RW / MT, 1, 1);
        inkling2_q8p_chain_tc_kernel<CT, CG, RW, MT><<<grid, block, SMEM, stream>>>(
            wp, x, y, in_dim, out_dim, ncols);
        CUDA_CHECK_LAST();
        return;
    }

    if ((in_dim % 128) == 0 && ncols <= 3) {
        dim3 grid((unsigned)((out_dim + 3) / 4), 1, 1);
        dim3 block(128, 1, 1);
        if ((in_dim % 256) == 0) {
            switch (ncols) {
                case 1: inkling2_q8p_chain_gemv_kernel<1, true><<<grid, block, 0, stream>>>(wp, x, y, in_dim, out_dim); break;
                case 2: inkling2_q8p_chain_gemv_kernel<2, true><<<grid, block, 0, stream>>>(wp, x, y, in_dim, out_dim); break;
                case 3: inkling2_q8p_chain_gemv_kernel<3, true><<<grid, block, 0, stream>>>(wp, x, y, in_dim, out_dim); break;
            }
        } else {
            switch (ncols) {
                case 1: inkling2_q8p_chain_gemv_kernel<1, false><<<grid, block, 0, stream>>>(wp, x, y, in_dim, out_dim); break;
                case 2: inkling2_q8p_chain_gemv_kernel<2, false><<<grid, block, 0, stream>>>(wp, x, y, in_dim, out_dim); break;
                case 3: inkling2_q8p_chain_gemv_kernel<3, false><<<grid, block, 0, stream>>>(wp, x, y, in_dim, out_dim); break;
            }
        }
        CUDA_CHECK_LAST();
        return;
    }

    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
    switch (ncols) {
        case 1: inkling2_q8p_dp4a_ncols_kernel<RPB, 1><<<grid, block, 0, stream>>>(wp, x, y, nblk, out_dim); break;
        case 2: inkling2_q8p_dp4a_ncols_kernel<RPB, 2><<<grid, block, 0, stream>>>(wp, x, y, nblk, out_dim); break;
        case 3: inkling2_q8p_dp4a_ncols_kernel<RPB, 3><<<grid, block, 0, stream>>>(wp, x, y, nblk, out_dim); break;
        case 4: inkling2_q8p_dp4a_ncols_kernel<RPB, 4><<<grid, block, 0, stream>>>(wp, x, y, nblk, out_dim); break;
        case 5: inkling2_q8p_dp4a_ncols_kernel<RPB, 5><<<grid, block, 0, stream>>>(wp, x, y, nblk, out_dim); break;
        case 6: inkling2_q8p_dp4a_ncols_kernel<RPB, 6><<<grid, block, 0, stream>>>(wp, x, y, nblk, out_dim); break;
        case 7: inkling2_q8p_dp4a_ncols_kernel<RPB, 7><<<grid, block, 0, stream>>>(wp, x, y, nblk, out_dim); break;
        case 8: inkling2_q8p_dp4a_ncols_kernel<RPB, 8><<<grid, block, 0, stream>>>(wp, x, y, nblk, out_dim); break;
    }
    CUDA_CHECK_LAST();
}

void inkling2_mat_vec_q8_0_q8_1_ncols_stream(
        const void *d_w, const void *d_xq8, float *d_y, int in_dim, int out_dim, int ncols, cudaStream_t stream) {
    if (ncols <= 0 || out_dim <= 0) return;
    if (in_dim % QK8_0 != 0) {
        fprintf(stderr, "[INKLING2 GPU] mat_vec_q8_0_q8_1_ncols: in_dim=%d not divisible by 32\n", in_dim);
        abort();
    }
    const int nblk = in_dim / QK8_0;
    const half *scales = q8p_lookup(d_w);
    const inkling2_block_q8_1 *x = (const inkling2_block_q8_1 *)d_xq8;
    float *y = d_y;
    int rem = ncols;

    if (scales) {
        inkling2_q8_planes_t wp{ (const int8_t *)d_w, scales };
        while (rem > 0) {
            int step = (rem > INKLING2_MAX_NCOLS) ? INKLING2_MAX_NCOLS : rem;
            launch_q8p_q8_1_ncols(wp, x, y, in_dim, out_dim, step, stream);
            x += (size_t)step * nblk;
            y += (size_t)step * out_dim;
            rem -= step;
        }
        return;
    }

    const block_q8_0 *w = (const block_q8_0 *)d_w;
    while (rem > 0) {
        int step = (rem > INKLING2_MAX_NCOLS) ? INKLING2_MAX_NCOLS : rem;
        switch (step) {
            case 1: {
                const int evict = l2_evict_enabled();
                if (out_dim >= 65536) {
                    constexpr int RPB = 8;
                    if (evict) {
                        inkling2_mat_vec_q8_0_q8_1_kernel<RPB, true><<<dim3((unsigned)((out_dim + RPB - 1) / RPB)), dim3(32, RPB), 0, stream>>>(
                            w, x, y, nblk, out_dim);
                    } else {
                        inkling2_mat_vec_q8_0_q8_1_kernel<RPB, false><<<dim3((unsigned)((out_dim + RPB - 1) / RPB)), dim3(32, RPB), 0, stream>>>(
                            w, x, y, nblk, out_dim);
                    }
                } else {
                    constexpr int RPB = 4;
                    if (evict) {
                        inkling2_mat_vec_q8_0_q8_1_kernel<RPB, true><<<dim3((unsigned)((out_dim + RPB - 1) / RPB)), dim3(32, RPB), 0, stream>>>(
                            w, x, y, nblk, out_dim);
                    } else {
                        inkling2_mat_vec_q8_0_q8_1_kernel<RPB, false><<<dim3((unsigned)((out_dim + RPB - 1) / RPB)), dim3(32, RPB), 0, stream>>>(
                            w, x, y, nblk, out_dim);
                    }
                }
                CUDA_CHECK_LAST();
                break;
            }
            case 2: launch_mat_vec_q8_0_q8_1_ncols<2>(w, x, y, nblk, out_dim, stream); break;
            case 3: launch_mat_vec_q8_0_q8_1_ncols<3>(w, x, y, nblk, out_dim, stream); break;
            case 4: launch_mat_vec_q8_0_q8_1_ncols<4>(w, x, y, nblk, out_dim, stream); break;
            case 5: launch_mat_vec_q8_0_q8_1_ncols<5>(w, x, y, nblk, out_dim, stream); break;
            case 6: launch_mat_vec_q8_0_q8_1_ncols<6>(w, x, y, nblk, out_dim, stream); break;
            case 7: launch_mat_vec_q8_0_q8_1_ncols<7>(w, x, y, nblk, out_dim, stream); break;
            case 8: launch_mat_vec_q8_0_q8_1_ncols<8>(w, x, y, nblk, out_dim, stream); break;
        }
        x += (size_t)step * nblk;
        y += (size_t)step * out_dim;
        rem -= step;
    }
}

void inkling2_mat_vec_q8_0_q8_1_ncols(
        const void *d_w, const void *d_xq8, float *d_y, int in_dim, int out_dim, int ncols) {
    inkling2_mat_vec_q8_0_q8_1_ncols_stream(d_w, d_xq8, d_y, in_dim, out_dim, ncols, g_stream);
}

template <int ROWS_PER_BLOCK, int NCOLS>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_q8p_f32_ncols_kernel(
        inkling2_q8_planes_t w,
        const float * __restrict__ x,
        float * __restrict__ y,
        int nblk,
        int in_dim,
        int out_dim) {
    const int row  = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const int8_t * __restrict__ rc = w.codes  + (size_t)row * in_dim;
    const half   * __restrict__ rs = w.scales + (size_t)row * nblk;

    float sum[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) sum[c] = 0.0f;

    for (int b = 0; b < nblk; ++b) {
        const float wv = __half2float(rs[b]) * (float)rc[b * QK8_0 + lane];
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

template <int ROWS_PER_BLOCK, int NCOLS, bool L2_EVICT>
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
        const float d = half_bits_to_f32(ldg_weight_u16<L2_EVICT>(&blk->d));
        const int8_t qv = (int8_t)ldg_weight_u8<L2_EVICT>((const uint8_t *)&blk->qs[lane]);
        const float wv = d * (float)qv;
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
        const block_q8_0 *w, const half *scales, const float *x, float *y, int nblk, int in_dim, int out_dim) {
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid((unsigned)((out_dim + RPB - 1) / RPB), 1, 1);
    if (scales) {
        inkling2_q8_planes_t wp{ (const int8_t *)w, scales };
        inkling2_q8p_f32_ncols_kernel<RPB, NCOLS><<<grid, block, 0, g_stream>>>(
            wp, x, y, nblk, in_dim, out_dim);
    } else if (l2_evict_enabled()) {
        inkling2_mat_vec_q8_0_f32_ncols_kernel<RPB, NCOLS, true><<<grid, block, 0, g_stream>>>(
            w, x, y, nblk, in_dim, out_dim);
    } else {
        inkling2_mat_vec_q8_0_f32_ncols_kernel<RPB, NCOLS, false><<<grid, block, 0, g_stream>>>(
            w, x, y, nblk, in_dim, out_dim);
    }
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
    const half *scales = q8p_lookup(d_w);
    const block_q8_0 *w = (const block_q8_0 *)d_w;
    const float *x = d_x;
    float *y = d_y;
    int rem = ncols;
    while (rem > 0) {
        int step = (rem > INKLING2_MAX_NCOLS) ? INKLING2_MAX_NCOLS : rem;
        switch (step) {
            case 1: inkling2_mat_vec_q8_0_f32(w, x, y, in_dim, out_dim); break;
            case 2: launch_mat_vec_q8_0_f32_ncols<2>(w, scales, x, y, nblk, in_dim, out_dim); break;
            case 3: launch_mat_vec_q8_0_f32_ncols<3>(w, scales, x, y, nblk, in_dim, out_dim); break;
            case 4: launch_mat_vec_q8_0_f32_ncols<4>(w, scales, x, y, nblk, in_dim, out_dim); break;
            case 5: launch_mat_vec_q8_0_f32_ncols<5>(w, scales, x, y, nblk, in_dim, out_dim); break;
            case 6: launch_mat_vec_q8_0_f32_ncols<6>(w, scales, x, y, nblk, in_dim, out_dim); break;
            case 7: launch_mat_vec_q8_0_f32_ncols<7>(w, scales, x, y, nblk, in_dim, out_dim); break;
            case 8: launch_mat_vec_q8_0_f32_ncols<8>(w, scales, x, y, nblk, in_dim, out_dim); break;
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
            bool launched_split = false;
            switch (step) {
                case 2: launched_split = inkling2_attn_try_launch_split_gqa<2, false>(q, k, v, r, d_rel_bias, sinks, gate, d_k_cache, d_v_cache, nullptr, nullptr, out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, cur_pos, nullptr); break;
                case 3: launched_split = inkling2_attn_try_launch_split_gqa<3, false>(q, k, v, r, d_rel_bias, sinks, gate, d_k_cache, d_v_cache, nullptr, nullptr, out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, cur_pos, nullptr); break;
                case 4: launched_split = inkling2_attn_try_launch_split_gqa<4, false>(q, k, v, r, d_rel_bias, sinks, gate, d_k_cache, d_v_cache, nullptr, nullptr, out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, cur_pos, nullptr); break;
                case 5: launched_split = inkling2_attn_try_launch_split_gqa<5, false>(q, k, v, r, d_rel_bias, sinks, gate, d_k_cache, d_v_cache, nullptr, nullptr, out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, cur_pos, nullptr); break;
                case 6: launched_split = inkling2_attn_try_launch_split_gqa<6, false>(q, k, v, r, d_rel_bias, sinks, gate, d_k_cache, d_v_cache, nullptr, nullptr, out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, cur_pos, nullptr); break;
                case 7: launched_split = inkling2_attn_try_launch_split_gqa<7, false>(q, k, v, r, d_rel_bias, sinks, gate, d_k_cache, d_v_cache, nullptr, nullptr, out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, cur_pos, nullptr); break;
                case 8: launched_split = inkling2_attn_try_launch_split_gqa<8, false>(q, k, v, r, d_rel_bias, sinks, gate, d_k_cache, d_v_cache, nullptr, nullptr, out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, cur_pos, nullptr); break;
            }
            if (!launched_split) {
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

template <int KVF>
static void inkling2_attn_ncols_dev_kv_typed(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        void        *d_k_cache,
        void        *d_v_cache,
        void        *d_k_scale,
        void        *d_v_scale,
        float       *d_out,
        int          n_head,
        int          n_kv,
        int          n_rel,
        int          n_extent,
        int          kv_cap,
        int          is_swa,
        const int   *d_pos0,
        int          ncols) {
    dim3 grid_kv((unsigned)n_kv, (unsigned)ncols, 1);
    inkling2_kv_write_q_kernel<KVF><<<grid_kv, 32, 0, g_stream>>>(
        d_k, d_v, d_k_cache, d_v_cache, d_k_scale, d_v_scale,
        n_kv, kv_cap, is_swa, 0, d_pos0, ncols);
    CUDA_CHECK_LAST();

    bool launched_split = false;
    switch (ncols) {
        case 2: launched_split = inkling2_attn_try_launch_split_gqa<2, true, KVF>(d_q, nullptr, nullptr, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 3: launched_split = inkling2_attn_try_launch_split_gqa<3, true, KVF>(d_q, nullptr, nullptr, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 4: launched_split = inkling2_attn_try_launch_split_gqa<4, true, KVF>(d_q, nullptr, nullptr, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 5: launched_split = inkling2_attn_try_launch_split_gqa<5, true, KVF>(d_q, nullptr, nullptr, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 6: launched_split = inkling2_attn_try_launch_split_gqa<6, true, KVF>(d_q, nullptr, nullptr, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 7: launched_split = inkling2_attn_try_launch_split_gqa<7, true, KVF>(d_q, nullptr, nullptr, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 8: launched_split = inkling2_attn_try_launch_split_gqa<8, true, KVF>(d_q, nullptr, nullptr, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
    }
    if (!launched_split) {
        fprintf(stderr, "[INKLING2 GPU] ERROR: split_gqa required for quantized KV ncols\n");
        abort();
    }
}

void inkling2_attn_f32_ncols_dev_kv(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        void        *d_k_cache,
        void        *d_v_cache,
        void        *d_k_scale,
        void        *d_v_scale,
        int          kv_type,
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
        fprintf(stderr, "[INKLING2 GPU] attn_f32_ncols_dev_kv: unsupported head_dim=%d n_rel=%d ncols=%d\n",
                head_dim, n_rel, ncols);
        abort();
    }
    if (ncols == 1) {
        inkling2_attn_f32_dev_kv(
            d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
            d_k_cache, d_v_cache, d_k_scale, d_v_scale, kv_type, d_out,
            n_head, n_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, d_pos0);
        return;
    }
    const int eff = is_swa ? INKLING2_KV_F16 : kv_type;
    if (eff == INKLING2_KV_Q8) {
        inkling2_attn_ncols_dev_kv_typed<INKLING2_KV_Q8>(
            d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
            d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out,
            n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0, ncols);
        return;
    }
    if (eff == INKLING2_KV_K8V4) {
        inkling2_attn_ncols_dev_kv_typed<INKLING2_KV_K8V4>(
            d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
            d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out,
            n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0, ncols);
        return;
    }
    inkling2_attn_f32_ncols_dev(
        d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
        d_k_cache, d_v_cache, d_out,
        n_head, n_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, d_pos0, ncols);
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
    bool launched_split = false;
    switch (ncols) {
        case 2: launched_split = inkling2_attn_try_launch_split_gqa<2, false>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, nullptr, nullptr, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 3: launched_split = inkling2_attn_try_launch_split_gqa<3, false>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, nullptr, nullptr, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 4: launched_split = inkling2_attn_try_launch_split_gqa<4, false>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, nullptr, nullptr, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 5: launched_split = inkling2_attn_try_launch_split_gqa<5, false>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, nullptr, nullptr, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 6: launched_split = inkling2_attn_try_launch_split_gqa<6, false>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, nullptr, nullptr, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 7: launched_split = inkling2_attn_try_launch_split_gqa<7, false>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, nullptr, nullptr, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
        case 8: launched_split = inkling2_attn_try_launch_split_gqa<8, false>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, d_k_cache, d_v_cache, nullptr, nullptr, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, 0, d_pos0); break;
    }
    if (!launched_split) {
        switch (ncols) {
            case 2: launch_attn_decode_f16_ncols_dev<2>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
            case 3: launch_attn_decode_f16_ncols_dev<3>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
            case 4: launch_attn_decode_f16_ncols_dev<4>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
            case 5: launch_attn_decode_f16_ncols_dev<5>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
            case 6: launch_attn_decode_f16_ncols_dev<6>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
            case 7: launch_attn_decode_f16_ncols_dev<7>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
            case 8: launch_attn_decode_f16_ncols_dev<8>(d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate, (const __half *)d_k_cache, (const __half *)d_v_cache, d_out, n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, d_pos0); break;
        }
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

template <bool L2_EVICT>
static __device__ __forceinline__ nvfp4_decoded_kqs_t load_nvfp4_kqs(
        const inkling2_block_nvfp4 * __restrict__ bq4, int kqs) {
    nvfp4_decoded_kqs_t out;
#pragma unroll
    for (int i = 0; i < INKLING2_VDR_NVFP4_Q8_1 / 2; ++i) {
        const int iqs0 = kqs + 2 * i;
        const int iqs1 = iqs0 + 1;
        const int is   = iqs0 >> 1;
        out.v0[i] = get_int_from_table_16_fp4(get_int_b4_w<L2_EVICT>(bq4->qs, iqs0));
        out.v1[i] = get_int_from_table_16_fp4(get_int_b4_w<L2_EVICT>(bq4->qs, iqs1));
        out.dw[i] = ue4m3_to_fp32_dev(ldg_weight_u8<L2_EVICT>(&bq4->d[is]));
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

template <int ROWS_PER_BLOCK, bool IS_NVFP4, int NCOLS, bool L2_EVICT>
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
            const nvfp4_decoded_kqs_t wg = load_nvfp4_kqs<L2_EVICT>(rg + kbx, kqs);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (mask & (1u << c)) {
                    const inkling2_block_q8_1 *xk = xq8 + (size_t)c * nblk_q8 + kbx * 2;
                    g_dot[c] += dot_nvfp4_decoded_q8_1(wg, xk, kqs);
                }
            }
            const nvfp4_decoded_kqs_t wu = load_nvfp4_kqs<L2_EVICT>(ru + kbx, kqs);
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
            const q8_0_decoded_kqs_t wg = load_q8_0_kqs<L2_EVICT>(rg + kbx, kqs);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (mask & (1u << c)) {
                    const inkling2_block_q8_1 *xk = xq8 + (size_t)c * nblk_q8 + kbx;
                    g_dot[c] += dot_q8_0_decoded_q8_1(wg, xk, kqs);
                }
            }
            const q8_0_decoded_kqs_t wu = load_q8_0_kqs<L2_EVICT>(ru + kbx, kqs);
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

template <int ROWS_PER_BLOCK, bool IS_NVFP4, int NCOLS, bool L2_EVICT>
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
                const nvfp4_decoded_kqs_t bw = load_nvfp4_kqs<L2_EVICT>(rw + kbx, kqs);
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
                const q8_0_decoded_kqs_t bw = load_q8_0_kqs<L2_EVICT>(rw + kbx, kqs);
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

constexpr int MOE_SWZ_TILE_Q8 = 32; // 32 Q8_1 blocks = 1024 elements

static __device__ __forceinline__ int moe_swz4(int idx4) {
    return idx4 ^ ((idx4 >> 3) & 1);
}

static __device__ __forceinline__ float dot_nvfp4_decoded_q8_1_smem(
        const nvfp4_decoded_kqs_t &w,
        const int4 &u0,
        const int4 &u1,
        float ds) {
    int sumi0 = __dp4a(w.v0[0].x, u0.x, 0);
    sumi0     = __dp4a(w.v0[0].y, u0.z, sumi0);
    sumi0     = __dp4a(w.v1[0].x, u0.y, sumi0);
    sumi0     = __dp4a(w.v1[0].y, u0.w, sumi0);
    float sum = (w.dw[0] * ds) * (float)sumi0;

    int sumi1 = __dp4a(w.v0[1].x, u1.x, 0);
    sumi1     = __dp4a(w.v0[1].y, u1.z, sumi1);
    sumi1     = __dp4a(w.v1[1].x, u1.y, sumi1);
    sumi1     = __dp4a(w.v1[1].y, u1.w, sumi1);
    sum      += (w.dw[1] * ds) * (float)sumi1;
    return sum;
}

template <int ROWS_PER_BLOCK, bool IS_NVFP4, int NCOLS, bool L2_EVICT>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_hit_gate_up_situ_q8_1_swz_ncols_kernel(
        inkling2_hit_gu_ncols_args_t args,
        const inkling2_block_q8_1 * __restrict__ xq8,
        float * __restrict__ act_out,
        int n_embd,
        int ffn_dim,
        float situ_beta,
        float situ_linear_beta) {
    const int u = (int)blockIdx.y;
    const uint32_t mask = args.col_mask[u];
    if (!mask) return;

    const int row       = (int)blockIdx.x * ROWS_PER_BLOCK + (int)threadIdx.y;
    const bool row_valid = (row < ffn_dim);
    const int lane      = (int)threadIdx.x;
    const int tid       = (int)threadIdx.y * 32 + lane;
    constexpr int NT    = ROWS_PER_BLOCK * 32;

    const float sc      = args.scale_gu[u];
    const int   nblk_q8 = n_embd / INKLING2_QK8_1;

    __shared__ __align__(16) int4 s_qs[NCOLS][MOE_SWZ_TILE_Q8 * 2];
    __shared__ float s_ds[NCOLS][MOE_SWZ_TILE_Q8];

    float g_dot[NCOLS], u_dot[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        g_dot[c] = 0.0f;
        u_dot[c] = 0.0f;
    }

    for (int kb_q8 = 0; kb_q8 < nblk_q8; kb_q8 += MOE_SWZ_TILE_Q8) {
        const int tile_blks = min(MOE_SWZ_TILE_Q8, nblk_q8 - kb_q8);
        const int total_words = tile_blks * 9;
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (mask & (1u << c)) {
                const int32_t *src = reinterpret_cast<const int32_t *>(xq8 + (size_t)c * nblk_q8 + kb_q8);
                for (int i = tid; i < total_words; i += NT) {
                    const int32_t val = src[i];
                    const int b = i / 9;
                    const int r = i - b * 9;
                    if (r == 0) {
                        union { int32_t i32; __half2 h2; } cv;
                        cv.i32 = val;
                        s_ds[c][b] = __low2float(cv.h2);
                    } else {
                        const int w    = r - 1;
                        const int idx4 = (b << 1) | (w >> 2);
                        reinterpret_cast<int32_t *>(s_qs[c])[moe_swz4(idx4) * 4 + (w & 3)] = val;
                    }
                }
            }
        }
        __syncthreads();

        if (IS_NVFP4) {
            const int nblk = n_embd / QK_NVFP4;
            const int kbx  = (kb_q8 >> 1) + (lane >> 1);
            if (row_valid && kbx < nblk) {
                const inkling2_block_nvfp4 *base = (const inkling2_block_nvfp4 *)args.d_gu[u];
                const inkling2_block_nvfp4 *rg   = base + (size_t)row * nblk;
                const inkling2_block_nvfp4 *ru   = base + (size_t)(ffn_dim + row) * nblk;
                const int kqs = 4 * (lane & 1);
                const nvfp4_decoded_kqs_t wg = load_nvfp4_kqs<L2_EVICT>(rg + kbx, kqs);
                const nvfp4_decoded_kqs_t wu = load_nvfp4_kqs<L2_EVICT>(ru + kbx, kqs);
                const int swz0 = moe_swz4(2 * lane + 0);
                const int swz1 = moe_swz4(2 * lane + 1);
#pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                    if (mask & (1u << c)) {
                        const int4  u0 = s_qs[c][swz0];
                        const int4  u1 = s_qs[c][swz1];
                        const float ds = s_ds[c][lane];
                        g_dot[c] += dot_nvfp4_decoded_q8_1_smem(wg, u0, u1, ds);
                        u_dot[c] += dot_nvfp4_decoded_q8_1_smem(wu, u0, u1, ds);
                    }
                }
            }
        } else {
            const int nblk = n_embd / QK8_0;
            const block_q8_0 *base = (const block_q8_0 *)args.d_gu[u];
            const block_q8_0 *rg   = base + (size_t)row * nblk;
            const block_q8_0 *ru   = base + (size_t)(ffn_dim + row) * nblk;
            const int kqs = 2 * (lane & 3);
            for (int sub = 0; sub < tile_blks; sub += 8) {
                const int kbx_loc = sub + (lane >> 2);
                const int kbx     = kb_q8 + kbx_loc;
                if (row_valid && kbx < nblk) {
                    const q8_0_decoded_kqs_t wg = load_q8_0_kqs<L2_EVICT>(rg + kbx, kqs);
                    const q8_0_decoded_kqs_t wu = load_q8_0_kqs<L2_EVICT>(ru + kbx, kqs);
                    const int swz = moe_swz4((kbx_loc << 1) | ((lane & 3) >> 1));
                    const int half2_idx = lane & 1;
#pragma unroll
                    for (int c = 0; c < NCOLS; ++c) {
                        if (mask & (1u << c)) {
                            const int2  u2 = reinterpret_cast<const int2 *>(&s_qs[c][swz])[half2_idx];
                            const float ds = s_ds[c][kbx_loc];
                            int sg = __dp4a(wg.v[0], u2.x, 0);
                            sg     = __dp4a(wg.v[1], u2.y, sg);
                            g_dot[c] += wg.dw * ds * (float)sg;
                            int su = __dp4a(wu.v[0], u2.x, 0);
                            su     = __dp4a(wu.v[1], u2.y, su);
                            u_dot[c] += wu.dw * ds * (float)su;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    const int pbase = args.pair_base[u];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        if (mask & (1u << c)) {
            const float gs = warp_reduce_sum_f(g_dot[c]);
            const float us = warp_reduce_sum_f(u_dot[c]);
            if (row_valid && lane == 0) {
                const int slot = pbase + __popc(mask & ((1u << c) - 1u));
                act_out[(size_t)slot * ffn_dim + row] = situ_act(
                    gs * sc, us * sc, situ_beta, situ_linear_beta);
            }
        }
    }
}

template <int ROWS_PER_BLOCK, bool IS_NVFP4, int NCOLS, bool L2_EVICT>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_hit_down_sum_q8_1_swz_ncols_kernel(
        inkling2_hit_dn_ncols_args_t args,
        const inkling2_block_q8_1 * __restrict__ act_q8,
        float * __restrict__ out,
        int ffn_dim,
        int n_embd) {
    const int  row       = (int)blockIdx.x * ROWS_PER_BLOCK + (int)threadIdx.y;
    const bool row_valid = (row < n_embd);
    const int  lane      = (int)threadIdx.x;
    const int  tid       = (int)threadIdx.y * 32 + lane;
    constexpr int NT     = ROWS_PER_BLOCK * 32;
    const int  nblk_q8   = ffn_dim / INKLING2_QK8_1;

    __shared__ __align__(16) int4 s_qs[NCOLS][MOE_SWZ_TILE_Q8 * 2];
    __shared__ float s_ds[NCOLS][MOE_SWZ_TILE_Q8];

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

        for (int kb_q8 = 0; kb_q8 < nblk_q8; kb_q8 += MOE_SWZ_TILE_Q8) {
            const int tile_blks = min(MOE_SWZ_TILE_Q8, nblk_q8 - kb_q8);
            const int total_words = tile_blks * 9;
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (mask & (1u << c)) {
                    const int slot = pbase + __popc(mask & ((1u << c) - 1u));
                    const int32_t *src = reinterpret_cast<const int32_t *>(act_q8 + (size_t)slot * nblk_q8 + kb_q8);
                    for (int i = tid; i < total_words; i += NT) {
                        const int32_t val = src[i];
                        const int b = i / 9;
                        const int r = i - b * 9;
                        if (r == 0) {
                            union { int32_t i32; __half2 h2; } cv;
                            cv.i32 = val;
                            s_ds[c][b] = __low2float(cv.h2);
                        } else {
                            const int w    = r - 1;
                            const int idx4 = (b << 1) | (w >> 2);
                            reinterpret_cast<int32_t *>(s_qs[c])[moe_swz4(idx4) * 4 + (w & 3)] = val;
                        }
                    }
                }
            }
            __syncthreads();

            if (IS_NVFP4) {
                const int nblk = ffn_dim / QK_NVFP4;
                const int kbx  = (kb_q8 >> 1) + (lane >> 1);
                if (row_valid && kbx < nblk) {
                    const inkling2_block_nvfp4 *rw = (const inkling2_block_nvfp4 *)args.d_down[u] + (size_t)row * nblk;
                    const int kqs = 4 * (lane & 1);
                    const nvfp4_decoded_kqs_t bw = load_nvfp4_kqs<L2_EVICT>(rw + kbx, kqs);
                    const int swz0 = moe_swz4(2 * lane + 0);
                    const int swz1 = moe_swz4(2 * lane + 1);
#pragma unroll
                    for (int c = 0; c < NCOLS; ++c) {
                        if (mask & (1u << c)) {
                            const int4  u0 = s_qs[c][swz0];
                            const int4  u1 = s_qs[c][swz1];
                            const float ds = s_ds[c][lane];
                            dot[c] += dot_nvfp4_decoded_q8_1_smem(bw, u0, u1, ds);
                        }
                    }
                }
            } else {
                const int nblk = ffn_dim / QK8_0;
                const block_q8_0 *rw = (const block_q8_0 *)args.d_down[u] + (size_t)row * nblk;
                const int kqs = 2 * (lane & 3);
                for (int sub = 0; sub < tile_blks; sub += 8) {
                    const int kbx_loc = sub + (lane >> 2);
                    const int kbx     = kb_q8 + kbx_loc;
                    if (row_valid && kbx < nblk) {
                        const q8_0_decoded_kqs_t bw = load_q8_0_kqs<L2_EVICT>(rw + kbx, kqs);
                        const int swz = moe_swz4((kbx_loc << 1) | ((lane & 3) >> 1));
                        const int half2_idx = lane & 1;
#pragma unroll
                        for (int c = 0; c < NCOLS; ++c) {
                            if (mask & (1u << c)) {
                                const int2  u2 = reinterpret_cast<const int2 *>(&s_qs[c][swz])[half2_idx];
                                const float ds = s_ds[c][kbx_loc];
                                int sumi = __dp4a(bw.v[0], u2.x, 0);
                                sumi     = __dp4a(bw.v[1], u2.y, sumi);
                                dot[c] += bw.dw * ds * (float)sumi;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            if (mask & (1u << c)) {
                const float dc = warp_reduce_sum_f(dot[c]);
                if (row_valid && lane == 0) {
                    total[c] += dc * args.scale_down_w[u][c];
                }
            }
        }
    }

    if (row_valid && lane == 0) {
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
    if (NCOLS >= 2 && inkling2_swz_moe_enabled()) {
        constexpr int RPB = 8;
        dim3 block(32, RPB, 1);
        dim3 grid_gu((unsigned)((ffn_dim + RPB - 1) / RPB), (unsigned)n_unique_hits, 1);
        dim3 grid_dn((unsigned)((n_embd  + RPB - 1) / RPB), 1, 1);

        if (l2_evict_enabled()) {
            inkling2_hit_gate_up_situ_q8_1_swz_ncols_kernel<RPB, IS_NVFP4, NCOLS, true><<<grid_gu, block, 0, g_stream>>>(
                gu_args, d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_quantize_q8_1(d_act_scratch, d_act_q8_scratch, n_active_pairs * ffn_dim);
            inkling2_hit_down_sum_q8_1_swz_ncols_kernel<RPB, IS_NVFP4, NCOLS, true><<<grid_dn, block, 0, g_stream>>>(
                dn_args, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_out, ffn_dim, n_embd);
            CUDA_CHECK_LAST();
        } else {
            inkling2_hit_gate_up_situ_q8_1_swz_ncols_kernel<RPB, IS_NVFP4, NCOLS, false><<<grid_gu, block, 0, g_stream>>>(
                gu_args, d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_quantize_q8_1(d_act_scratch, d_act_q8_scratch, n_active_pairs * ffn_dim);
            inkling2_hit_down_sum_q8_1_swz_ncols_kernel<RPB, IS_NVFP4, NCOLS, false><<<grid_dn, block, 0, g_stream>>>(
                dn_args, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_out, ffn_dim, n_embd);
            CUDA_CHECK_LAST();
        }
        return;
    }

    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);
    dim3 grid_gu((unsigned)((ffn_dim + RPB - 1) / RPB), (unsigned)n_unique_hits, 1);
    dim3 grid_dn((unsigned)((n_embd  + RPB - 1) / RPB), 1, 1);

    if (l2_evict_enabled()) {
        inkling2_hit_gate_up_situ_q8_1_ncols_kernel<RPB, IS_NVFP4, NCOLS, true><<<grid_gu, block, 0, g_stream>>>(
            gu_args, d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
        CUDA_CHECK_LAST();

        inkling2_quantize_q8_1(d_act_scratch, d_act_q8_scratch, n_active_pairs * ffn_dim);

        inkling2_hit_down_sum_q8_1_ncols_kernel<RPB, IS_NVFP4, NCOLS, true><<<grid_dn, block, 0, g_stream>>>(
            dn_args, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_out, ffn_dim, n_embd);
        CUDA_CHECK_LAST();
    } else {
        inkling2_hit_gate_up_situ_q8_1_ncols_kernel<RPB, IS_NVFP4, NCOLS, false><<<grid_gu, block, 0, g_stream>>>(
            gu_args, d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
        CUDA_CHECK_LAST();

        inkling2_quantize_q8_1(d_act_scratch, d_act_q8_scratch, n_active_pairs * ffn_dim);

        inkling2_hit_down_sum_q8_1_ncols_kernel<RPB, IS_NVFP4, NCOLS, false><<<grid_dn, block, 0, g_stream>>>(
            dn_args, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_out, ffn_dim, n_embd);
        CUDA_CHECK_LAST();
    }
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

// -----------------------------------------------------------------------------
// 11. H73: Mapped-Memory Doorbell Ring, Device-Planned GPU Hits, & Wait-Merge
// -----------------------------------------------------------------------------
static __device__ __forceinline__ unsigned long long gpu_globaltimer_ns(void) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void __launch_bounds__(256, 1) inkling2_db_ring_kernel(
        int                             visit,
        int                             phys_layer,
        int                             n_experts,
        int                             k_used,
        int                             ncols,
        int                             exact_flag,
        int                             n_embd,
        const inkling2_db_layer_pool_t * __restrict__ layer_pools,
        const int32_t                  * __restrict__ slot_of,
        const int32_t                  * __restrict__ topk_ids,
        const float                    * __restrict__ topk_w,
        const float                    * __restrict__ norm_x,
        inkling2_doorbell_t            *bell,
        float                          * __restrict__ bell_x,
        uint32_t                       * __restrict__ seq_dev,
        inkling2_db_plan_t             * __restrict__ plan) {
    __shared__ int    s_n_miss;
    __shared__ int8_t s_hit_u[256];

    const int tid = threadIdx.x;
    s_hit_u[tid] = -1;
    __syncthreads();

    if (tid == 0) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_system> abort_ref(bell->abort);
        const int aborted = (abort_ref.load(cuda::memory_order_acquire) != 0u) ? 1 : 0;

        const inkling2_db_layer_pool_t lp = layer_pools[phys_layer];
        const int32_t *layer_slots = slot_of + (size_t)phys_layer * n_experts;
        const int total_pairs = ncols * k_used;
        inkling2_db_visit_log_t *vl = (visit >= 0 && visit < INKLING2_DB_MAX_SLOTS)
                                      ? &bell->visit_log[visit] : nullptr;
        if (vl) {
            vl->phys_layer = phys_layer;
            vl->n_ids      = total_pairs;
        }

        plan->exact_flag = exact_flag;
        plan->ncols      = ncols;

        if (ncols == 1 || exact_flag != 0) {
            int n_hits = 0;
            int n_miss = 0;
            for (int c = 0; c < ncols; ++c) {
                const int c_start = n_hits;
                for (int k = 0; k < k_used; ++k) {
                    const int idx  = c * k_used + k;
                    const int e    = topk_ids[idx];
                    const int slot = (e >= 0 && e < n_experts) ? layer_slots[e] : -1;
                    if (vl) {
                        vl->topk_ids[idx] = e;
                        vl->slot_ids[idx] = slot;
                    }
                    if (slot >= 0) {
                        plan->hit_gu[n_hits]     = lp.d_pool_gu + (size_t)slot * lp.gu_stride;
                        plan->hit_dn[n_hits]     = lp.d_pool_down + (size_t)slot * lp.down_stride;
                        plan->hit_s_gu[n_hits]   = lp.d_scale_gu ? lp.d_scale_gu[e] : 1.0f;
                        const float sd           = lp.d_scale_down ? lp.d_scale_down[e] : 1.0f;
                        plan->hit_s_dn_w[n_hits] = sd * topk_w[idx];
                        plan->hit_col[n_hits]    = (uint8_t)c;
                        n_hits++;
                    } else {
                        n_miss++;
                    }
                }
                plan->col_hit_start[c] = c_start;
                plan->col_hit_count[c] = n_hits - c_start;
            }
            plan->n_hits         = n_hits;
            plan->n_active_pairs = n_hits;
            s_n_miss             = aborted ? 0 : n_miss;
        } else {
            int n_uniq_hits = 0;
            int n_miss      = 0;
            int hit_eids[INKLING2_DB_MAX_PAIRS];
            for (int c = 0; c < ncols; ++c) {
                for (int k = 0; k < k_used; ++k) {
                    const int idx  = c * k_used + k;
                    const int e    = topk_ids[idx];
                    const int slot = (e >= 0 && e < n_experts) ? layer_slots[e] : -1;
                    if (vl) {
                        vl->topk_ids[idx] = e;
                        vl->slot_ids[idx] = slot;
                    }
                    if (slot >= 0) {
                        int u = -1;
                        if (e < 256) {
                            u = (int)s_hit_u[e];
                        } else {
                            for (int j = 0; j < n_uniq_hits; ++j) {
                                if (hit_eids[j] == e) {
                                    u = j;
                                    break;
                                }
                            }
                        }
                        if (u < 0) {
                            u = n_uniq_hits++;
                            if (e < 256) {
                                s_hit_u[e] = (int8_t)u;
                            } else {
                                hit_eids[u] = e;
                            }
                            plan->hit_gu[u]   = lp.d_pool_gu + (size_t)slot * lp.gu_stride;
                            plan->hit_dn[u]   = lp.d_pool_down + (size_t)slot * lp.down_stride;
                            plan->hit_s_gu[u] = lp.d_scale_gu ? lp.d_scale_gu[e] : 1.0f;
                            plan->col_mask[u] = 0u;
                            for (int cc = 0; cc < ncols; ++cc) {
                                plan->scale_down_w[u][cc] = 0.0f;
                            }
                        }
                        const float sd = lp.d_scale_down ? lp.d_scale_down[e] : 1.0f;
                        plan->col_mask[u]         |= (1u << c);
                        plan->scale_down_w[u][c]  += sd * topk_w[idx];
                    } else {
                        n_miss++;
                    }
                }
            }
            int n_active = 0;
            for (int u = 0; u < n_uniq_hits; ++u) {
                plan->pair_base[u] = (uint16_t)n_active;
                n_active += __popc(plan->col_mask[u]);
            }
            plan->n_hits         = n_uniq_hits;
            plan->n_active_pairs = n_active;
            s_n_miss             = aborted ? 0 : n_miss;
        }
    }
    __syncthreads();

    if (s_n_miss == 0) {
        if (tid == 0) {
            plan->has_cpu = 0;
            plan->req_seq = 0;
        }
        return;
    }

    const int total_f  = ncols * n_embd;
    const int total_f4 = total_f >> 2;
    const float4 *src4 = reinterpret_cast<const float4 *>(norm_x);
    float4 *dst4       = reinterpret_cast<float4 *>(bell_x);
    for (int i = tid; i < total_f4; i += 256) {
        dst4[i] = src4[i];
    }
    for (int i = (total_f4 << 2) + tid; i < total_f; i += 256) {
        bell_x[i] = norm_x[i];
    }

    const int total_pairs = ncols * k_used;
    if (tid < total_pairs) {
        const int e = topk_ids[tid];
        const int32_t *layer_slots = slot_of + (size_t)phys_layer * n_experts;
        const int slot = (e >= 0 && e < n_experts) ? layer_slots[e] : -1;
        bell->topk_ids[tid] = e;
        bell->topk_w[tid]   = topk_w[tid];
        bell->slot_ids[tid] = slot;
    }
    if (tid == 0) {
        bell->phys_layer   = phys_layer;
        bell->ncols        = ncols;
        bell->k_used       = k_used;
        bell->exact_flag   = exact_flag;
        bell->n_miss_total = s_n_miss;
    }

    __syncthreads();
    __threadfence_system();

    if (tid == 0) {
        const uint32_t seq = (*seq_dev) + 1u;
        *seq_dev      = seq;
        plan->has_cpu = 1;
        plan->req_seq = seq;
        cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(bell->ring).store(seq, cuda::memory_order_release);
    }
}

__global__ void __launch_bounds__(256, 1) inkling2_db_quantize_q8_1_kernel(
        const float * __restrict__ x,
        inkling2_block_q8_1 * __restrict__ y,
        const inkling2_db_plan_t * __restrict__ plan,
        int ffn_dim,
        int use_active_pairs) {
    const int count = use_active_pairs ? plan->n_active_pairs : plan->n_hits;
    const int n     = count * ffn_dim;
    if (blockIdx.x * blockDim.x >= n) return;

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

template <int ROWS_PER_BLOCK, bool IS_NVFP4>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_db_hit_gate_up_situ_kernel(
        const inkling2_db_plan_t * __restrict__ plan,
        const float * __restrict__ x,
        float * __restrict__ act_out,
        int n_embd,
        int ffn_dim,
        float situ_beta,
        float situ_linear_beta) {
    const int k = blockIdx.y;
    if (k >= plan->n_hits) return;
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= ffn_dim) return;

    const int lane     = threadIdx.x;
    const float sc     = plan->hit_s_gu[k];
    const float *xk    = x + (size_t)plan->hit_col[k] * n_embd;
    const void *d_gu   = plan->hit_gu[k];

    float g_dot, u_dot;
    if (IS_NVFP4) {
        const int nblk = n_embd / 64;
        const inkling2_block_nvfp4 *base = (const inkling2_block_nvfp4 *)d_gu;
        g_dot = nvfp4_row_dot_warp<false>(base + (size_t)row * nblk, xk, nblk, lane);
        u_dot = nvfp4_row_dot_warp<false>(base + (size_t)(ffn_dim + row) * nblk, xk, nblk, lane);
    } else {
        const int nblk = n_embd / QK8_0;
        const block_q8_0 *base = (const block_q8_0 *)d_gu;
        const block_q8_0 *rg   = base + (size_t)row * nblk;
        const block_q8_0 *ru   = base + (size_t)(ffn_dim + row) * nblk;
        float sg = 0.0f, su = 0.0f;
        for (int b = 0; b < nblk; ++b) {
            const float xv = xk[b * QK8_0 + lane];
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
__global__ void inkling2_db_hit_down_sum_kernel(
        const inkling2_db_plan_t * __restrict__ plan,
        const float * __restrict__ act_in,
        float * __restrict__ out,
        int ffn_dim,
        int n_embd) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= n_embd) return;
    const int c     = blockIdx.y;
    const int lane  = threadIdx.x;
    const int start = plan->col_hit_start[c];
    const int end   = start + plan->col_hit_count[c];

    float total = 0.0f;
    for (int k = start; k < end; ++k) {
        const float *ak  = act_in + (size_t)k * ffn_dim;
        const void *d_dn = plan->hit_dn[k];
        float dot;
        if (IS_NVFP4) {
            const int nblk = ffn_dim / 64;
            const inkling2_block_nvfp4 *rw = (const inkling2_block_nvfp4 *)d_dn + (size_t)row * nblk;
            dot = nvfp4_row_dot_warp<false>(rw, ak, nblk, lane);
        } else {
            const int nblk = ffn_dim / QK8_0;
            const block_q8_0 *rw = (const block_q8_0 *)d_dn + (size_t)row * nblk;
            float s = 0.0f;
            for (int b = 0; b < nblk; ++b) {
                const float d = half_bits_to_f32(rw[b].d);
                s = fmaf(d * (float)rw[b].qs[lane], ak[b * QK8_0 + lane], s);
            }
            dot = warp_reduce_sum_f(s);
        }
        if (lane == 0) {
            total += dot * plan->hit_s_dn_w[k];
        }
    }

    if (lane == 0) {
        out[(size_t)c * n_embd + row] = total;
    }
}

template <int ROWS_PER_BLOCK, bool IS_NVFP4>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_db_hit_gate_up_situ_q8_1_kernel(
        const inkling2_db_plan_t * __restrict__ plan,
        const inkling2_block_q8_1 * __restrict__ xq8,
        float * __restrict__ act_out,
        int n_embd,
        int ffn_dim,
        float situ_beta,
        float situ_linear_beta) {
    const int k = blockIdx.y;
    if (k >= plan->n_hits) return;
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= ffn_dim) return;

    const int lane   = threadIdx.x;
    const float sc   = plan->hit_s_gu[k];
    const void *d_gu = plan->hit_gu[k];

    float g_dot = 0.0f, u_dot = 0.0f;
    if (IS_NVFP4) {
        const int nblk = n_embd / QK_NVFP4;
        const inkling2_block_nvfp4 *base = (const inkling2_block_nvfp4 *)d_gu;
        const inkling2_block_nvfp4 *rg   = base + (size_t)row * nblk;
        const inkling2_block_nvfp4 *ru   = base + (size_t)(ffn_dim + row) * nblk;
        constexpr int vdr = INKLING2_VDR_NVFP4_Q8_1;
        constexpr int tpsb = INKLING2_QI_NVFP4 / vdr;
        constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI_NVFP4;
        const int kqs = vdr * (lane % tpsb);
        for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
            const inkling2_block_q8_1 *xk = xq8 + kbx * 2;
            g_dot += vec_dot_nvfp4_q8_1_c<false>(rg + kbx, xk, kqs);
            u_dot += vec_dot_nvfp4_q8_1_c<false>(ru + kbx, xk, kqs);
        }
    } else {
        const int nblk = n_embd / QK8_0;
        const block_q8_0 *base = (const block_q8_0 *)d_gu;
        const block_q8_0 *rg   = base + (size_t)row * nblk;
        const block_q8_0 *ru   = base + (size_t)(ffn_dim + row) * nblk;
        constexpr int vdr = INKLING2_VDR_Q8_0_Q8_1;
        constexpr int tpsb = INKLING2_QI8_0 / vdr;
        constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI8_0;
        const int kqs = vdr * (lane % tpsb);
        for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
            const inkling2_block_q8_1 *xk = xq8 + kbx;
            g_dot += vec_dot_q8_0_q8_1_c<false>(rg + kbx, xk, kqs);
            u_dot += vec_dot_q8_0_q8_1_c<false>(ru + kbx, xk, kqs);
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
__global__ void inkling2_db_hit_down_sum_q8_1_kernel(
        const inkling2_db_plan_t * __restrict__ plan,
        const inkling2_block_q8_1 * __restrict__ act_q8,
        float * __restrict__ out,
        int ffn_dim,
        int n_embd) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= n_embd) return;
    const int lane    = threadIdx.x;
    const int nblk_q8 = ffn_dim / INKLING2_QK8_1;
    const int n_hits  = plan->n_hits;

    float total = 0.0f;
    for (int k = 0; k < n_hits; ++k) {
        const inkling2_block_q8_1 *ak = act_q8 + (size_t)k * nblk_q8;
        const void *d_dn = plan->hit_dn[k];
        float dot = 0.0f;
        if (IS_NVFP4) {
            const int nblk = ffn_dim / QK_NVFP4;
            const inkling2_block_nvfp4 *rw = (const inkling2_block_nvfp4 *)d_dn + (size_t)row * nblk;
            dot = nvfp4_row_dot_q8_1_warp<false>(rw, ak, nblk, lane);
        } else {
            const int nblk = ffn_dim / QK8_0;
            const block_q8_0 *rw = (const block_q8_0 *)d_dn + (size_t)row * nblk;
            constexpr int vdr = INKLING2_VDR_Q8_0_Q8_1;
            constexpr int tpsb = INKLING2_QI8_0 / vdr;
            constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI8_0;
            const int kqs = vdr * (lane % tpsb);
            for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
                dot += vec_dot_q8_0_q8_1_c<false>(rw + kbx, ak + kbx, kqs);
            }
            dot = warp_reduce_sum_f(dot);
        }
        if (lane == 0) {
            total += dot * plan->hit_s_dn_w[k];
        }
    }

    if (lane == 0) {
        out[row] = total;
    }
}

template <int ROWS_PER_BLOCK, bool IS_NVFP4, int NCOLS>
__launch_bounds__(ROWS_PER_BLOCK * 32, 1)
__global__ void inkling2_db_hit_gate_up_situ_q8_1_ncols_kernel(
        const inkling2_db_plan_t * __restrict__ plan,
        const inkling2_block_q8_1 * __restrict__ xq8,
        float * __restrict__ act_out,
        int n_embd,
        int ffn_dim,
        float situ_beta,
        float situ_linear_beta) {
    const int u = blockIdx.y;
    if (u >= plan->n_hits) return;
    const uint32_t mask = plan->col_mask[u];
    if (!mask) return;
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= ffn_dim) return;

    const int lane    = threadIdx.x;
    const float sc    = plan->hit_s_gu[u];
    const void *d_gu  = plan->hit_gu[u];
    const int nblk_q8 = n_embd / INKLING2_QK8_1;

    float g_dot[NCOLS], u_dot[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        g_dot[c] = 0.0f;
        u_dot[c] = 0.0f;
    }

    if (IS_NVFP4) {
        const int nblk = n_embd / QK_NVFP4;
        const inkling2_block_nvfp4 *base = (const inkling2_block_nvfp4 *)d_gu;
        const inkling2_block_nvfp4 *rg   = base + (size_t)row * nblk;
        const inkling2_block_nvfp4 *ru   = base + (size_t)(ffn_dim + row) * nblk;
        constexpr int vdr = INKLING2_VDR_NVFP4_Q8_1;
        constexpr int tpsb = INKLING2_QI_NVFP4 / vdr;
        constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI_NVFP4;
        const int kqs = vdr * (lane % tpsb);

        for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
            const nvfp4_decoded_kqs_t wg = load_nvfp4_kqs<false>(rg + kbx, kqs);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (mask & (1u << c)) {
                    const inkling2_block_q8_1 *xk = xq8 + (size_t)c * nblk_q8 + kbx * 2;
                    g_dot[c] += dot_nvfp4_decoded_q8_1(wg, xk, kqs);
                }
            }
            const nvfp4_decoded_kqs_t wu = load_nvfp4_kqs<false>(ru + kbx, kqs);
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
        const block_q8_0 *base = (const block_q8_0 *)d_gu;
        const block_q8_0 *rg   = base + (size_t)row * nblk;
        const block_q8_0 *ru   = base + (size_t)(ffn_dim + row) * nblk;
        constexpr int vdr = INKLING2_VDR_Q8_0_Q8_1;
        constexpr int tpsb = INKLING2_QI8_0 / vdr;
        constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI8_0;
        const int kqs = vdr * (lane % tpsb);

        for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
            const q8_0_decoded_kqs_t wg = load_q8_0_kqs<false>(rg + kbx, kqs);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (mask & (1u << c)) {
                    const inkling2_block_q8_1 *xk = xq8 + (size_t)c * nblk_q8 + kbx;
                    g_dot[c] += dot_q8_0_decoded_q8_1(wg, xk, kqs);
                }
            }
            const q8_0_decoded_kqs_t wu = load_q8_0_kqs<false>(ru + kbx, kqs);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                if (mask & (1u << c)) {
                    const inkling2_block_q8_1 *xk = xq8 + (size_t)c * nblk_q8 + kbx;
                    u_dot[c] += dot_q8_0_decoded_q8_1(wu, xk, kqs);
                }
            }
        }
    }

    const int pbase = plan->pair_base[u];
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
__global__ void inkling2_db_hit_down_sum_q8_1_ncols_kernel(
        const inkling2_db_plan_t * __restrict__ plan,
        const inkling2_block_q8_1 * __restrict__ act_q8,
        float * __restrict__ out,
        int ffn_dim,
        int n_embd) {
    const int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= n_embd) return;
    const int lane          = threadIdx.x;
    const int nblk_q8       = ffn_dim / INKLING2_QK8_1;
    const int n_unique_hits = plan->n_hits;

    float total[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) total[c] = 0.0f;

    for (int u = 0; u < n_unique_hits; ++u) {
        const uint32_t mask = plan->col_mask[u];
        if (!mask) continue;
        const int pbase  = plan->pair_base[u];
        const void *d_dn = plan->hit_dn[u];

        float dot[NCOLS];
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) dot[c] = 0.0f;

        if (IS_NVFP4) {
            const int nblk = ffn_dim / QK_NVFP4;
            const inkling2_block_nvfp4 *rw = (const inkling2_block_nvfp4 *)d_dn + (size_t)row * nblk;
            constexpr int vdr = INKLING2_VDR_NVFP4_Q8_1;
            constexpr int tpsb = INKLING2_QI_NVFP4 / vdr;
            constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI_NVFP4;
            const int kqs = vdr * (lane % tpsb);

            for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
                const nvfp4_decoded_kqs_t bw = load_nvfp4_kqs<false>(rw + kbx, kqs);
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
            const block_q8_0 *rw = (const block_q8_0 *)d_dn + (size_t)row * nblk;
            constexpr int vdr = INKLING2_VDR_Q8_0_Q8_1;
            constexpr int tpsb = INKLING2_QI8_0 / vdr;
            constexpr int blocks_per_iter = vdr * 32 / INKLING2_QI8_0;
            const int kqs = vdr * (lane % tpsb);

            for (int kbx = lane / tpsb; kbx < nblk; kbx += blocks_per_iter) {
                const q8_0_decoded_kqs_t bw = load_q8_0_kqs<false>(rw + kbx, kqs);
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
                    total[c] += dc * plan->scale_down_w[u][c];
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
static void launch_db_hit_q8_1_ncols(
        const inkling2_db_plan_t  *d_plan,
        const inkling2_block_q8_1 *d_xq8,
        float                     *d_act_scratch,
        void                      *d_act_q8_scratch,
        float                     *d_moe_out,
        int                        k_used,
        int                        n_embd,
        int                        ffn_dim,
        float                      situ_beta,
        float                      situ_linear_beta) {
    constexpr int RPB = 4;
    const int max_pairs = NCOLS * k_used;
    dim3 block(32, RPB, 1);
    dim3 grid_gu((unsigned)((ffn_dim + RPB - 1) / RPB), (unsigned)max_pairs, 1);
    dim3 grid_dn((unsigned)((n_embd  + RPB - 1) / RPB), 1, 1);

    inkling2_db_hit_gate_up_situ_q8_1_ncols_kernel<RPB, IS_NVFP4, NCOLS><<<grid_gu, block, 0, g_stream>>>(
        d_plan, d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
    CUDA_CHECK_LAST();

    const int q_blocks = (max_pairs * ffn_dim + 255) / 256;
    inkling2_db_quantize_q8_1_kernel<<<q_blocks, 256, 0, g_stream>>>(
        d_act_scratch, (inkling2_block_q8_1 *)d_act_q8_scratch, d_plan, ffn_dim, 1);
    CUDA_CHECK_LAST();

    inkling2_db_hit_down_sum_q8_1_ncols_kernel<RPB, IS_NVFP4, NCOLS><<<grid_dn, block, 0, g_stream>>>(
        d_plan, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_moe_out, ffn_dim, n_embd);
    CUDA_CHECK_LAST();
}

__global__ void __launch_bounds__(256, 1) inkling2_db_wait_merge_kernel(
        const inkling2_db_plan_t * __restrict__ plan,
        inkling2_doorbell_t       *bell,
        const float              * __restrict__ bell_out,
        float                    * __restrict__ moe_out,
        int                       n_elems,
        uint64_t                  watchdog_ns) {
    if (!plan->has_cpu) return;
    __shared__ int s_ok;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t want_seq = plan->req_seq;
        cuda::atomic_ref<uint32_t, cuda::thread_scope_system> ack_ref(bell->ack);
        cuda::atomic_ref<uint32_t, cuda::thread_scope_system> abort_ref(bell->abort);
        const unsigned long long t0 = gpu_globaltimer_ns();
        int ok = 0;
        for (;;) {
            if (ack_ref.load(cuda::memory_order_acquire) >= want_seq) {
                __threadfence_system();
                ok = 1;
                break;
            }
            if (abort_ref.load(cuda::memory_order_acquire) != 0u) {
                ok = 0;
                break;
            }
            if ((gpu_globaltimer_ns() - t0) > (unsigned long long)watchdog_ns) {
                abort_ref.store(1u, cuda::memory_order_release);
                ok = 0;
                break;
            }
            __nanosleep(50);
        }
        s_ok = ok;
    }
    __syncthreads();
    if (!s_ok) return;

    const int n4       = n_elems >> 2;
    const float4 *src4 = reinterpret_cast<const float4 *>(bell_out);
    float4 *dst4       = reinterpret_cast<float4 *>(moe_out);
    for (int i = tid; i < n4; i += 256) {
        const float4 a = dst4[i];
        const float4 b = __ldcv(src4 + i);
        dst4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    for (int i = (n4 << 2) + tid; i < n_elems; i += 256) {
        moe_out[i] += __ldcv(bell_out + i);
    }
}

void inkling2_doorbell_moe_step(
        int                             visit,
        int                             phys_layer,
        int                             exps_type,
        int                             n_experts,
        int                             k_used,
        int                             ncols,
        int                             exact,
        int                             n_embd,
        int                             ffn_dim,
        float                           situ_beta,
        float                           situ_linear_beta,
        const inkling2_db_layer_pool_t *d_layer_pools,
        const int32_t                  *d_slot_of,
        const int32_t                  *d_topk_ids,
        const float                    *d_topk_w,
        const float                    *d_norm_x,
        const void                     *d_xq8,
        float                          *d_act_scratch,
        void                           *d_act_q8_scratch,
        float                          *d_moe_out,
        inkling2_doorbell_t            *d_bell,
        float                          *d_bell_x,
        const float                    *d_bell_out,
        uint32_t                       *d_seq_dev,
        inkling2_db_plan_t             *d_plan,
        uint64_t                        watchdog_ns) {
    if (ncols < 1 || ncols > INKLING2_DB_MAX_BATCH || k_used < 1 || k_used > INKLING2_DB_MAX_TOPK) {
        fprintf(stderr, "[INKLING2 GPU] doorbell_moe_step: invalid ncols=%d k_used=%d\n", ncols, k_used);
        abort();
    }
    const bool is_nvfp4 = (exps_type == INKLING2_GGML_TYPE_NVFP4);
    if (!is_nvfp4 && exps_type != (int)GGML_TYPE_Q8_0) {
        fprintf(stderr, "[INKLING2 GPU] doorbell_moe_step: unsupported exps_type=%d\n", exps_type);
        abort();
    }

    const int eff_exact = (exact || !d_xq8) ? 1 : 0;

    // 1. Ring CPU doorbell if any selected experts miss in GPU cache snapshot
    inkling2_db_ring_kernel<<<1, 256, 0, g_stream>>>(
        visit, phys_layer, n_experts, k_used, ncols, eff_exact, n_embd,
        d_layer_pools, d_slot_of, d_topk_ids, d_topk_w, d_norm_x,
        d_bell, d_bell_x, d_seq_dev, d_plan);
    CUDA_CHECK_LAST();

    // 2. Evaluate GPU cache-hit experts concurrently with CPU miss evaluation
    constexpr int RPB = 4;
    dim3 block(32, RPB, 1);

    if (eff_exact) {
        const int max_pairs = ncols * k_used;
        dim3 grid_gu((unsigned)((ffn_dim + RPB - 1) / RPB), (unsigned)max_pairs, 1);
        dim3 grid_dn((unsigned)((n_embd  + RPB - 1) / RPB), (unsigned)ncols, 1);
        if (is_nvfp4) {
            inkling2_db_hit_gate_up_situ_kernel<RPB, true><<<grid_gu, block, 0, g_stream>>>(
                d_plan, d_norm_x, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_db_hit_down_sum_kernel<RPB, true><<<grid_dn, block, 0, g_stream>>>(
                d_plan, d_act_scratch, d_moe_out, ffn_dim, n_embd);
            CUDA_CHECK_LAST();
        } else {
            inkling2_db_hit_gate_up_situ_kernel<RPB, false><<<grid_gu, block, 0, g_stream>>>(
                d_plan, d_norm_x, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_db_hit_down_sum_kernel<RPB, false><<<grid_dn, block, 0, g_stream>>>(
                d_plan, d_act_scratch, d_moe_out, ffn_dim, n_embd);
            CUDA_CHECK_LAST();
        }
    } else if (ncols == 1) {
        dim3 grid_gu((unsigned)((ffn_dim + RPB - 1) / RPB), (unsigned)k_used, 1);
        dim3 grid_dn((unsigned)((n_embd  + RPB - 1) / RPB), 1, 1);
        const int q_blocks = (k_used * ffn_dim + 255) / 256;
        if (is_nvfp4) {
            inkling2_db_hit_gate_up_situ_q8_1_kernel<RPB, true><<<grid_gu, block, 0, g_stream>>>(
                d_plan, (const inkling2_block_q8_1 *)d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_db_quantize_q8_1_kernel<<<q_blocks, 256, 0, g_stream>>>(
                d_act_scratch, (inkling2_block_q8_1 *)d_act_q8_scratch, d_plan, ffn_dim, 0);
            CUDA_CHECK_LAST();
            inkling2_db_hit_down_sum_q8_1_kernel<RPB, true><<<grid_dn, block, 0, g_stream>>>(
                d_plan, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_moe_out, ffn_dim, n_embd);
            CUDA_CHECK_LAST();
        } else {
            inkling2_db_hit_gate_up_situ_q8_1_kernel<RPB, false><<<grid_gu, block, 0, g_stream>>>(
                d_plan, (const inkling2_block_q8_1 *)d_xq8, d_act_scratch, n_embd, ffn_dim, situ_beta, situ_linear_beta);
            CUDA_CHECK_LAST();
            inkling2_db_quantize_q8_1_kernel<<<q_blocks, 256, 0, g_stream>>>(
                d_act_scratch, (inkling2_block_q8_1 *)d_act_q8_scratch, d_plan, ffn_dim, 0);
            CUDA_CHECK_LAST();
            inkling2_db_hit_down_sum_q8_1_kernel<RPB, false><<<grid_dn, block, 0, g_stream>>>(
                d_plan, (const inkling2_block_q8_1 *)d_act_q8_scratch, d_moe_out, ffn_dim, n_embd);
            CUDA_CHECK_LAST();
        }
    } else {
        const inkling2_block_q8_1 *xq8 = (const inkling2_block_q8_1 *)d_xq8;
        if (is_nvfp4) {
            switch (ncols) {
                case 2: launch_db_hit_q8_1_ncols<true, 2>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 3: launch_db_hit_q8_1_ncols<true, 3>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 4: launch_db_hit_q8_1_ncols<true, 4>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 5: launch_db_hit_q8_1_ncols<true, 5>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 6: launch_db_hit_q8_1_ncols<true, 6>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 7: launch_db_hit_q8_1_ncols<true, 7>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 8: launch_db_hit_q8_1_ncols<true, 8>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            }
        } else {
            switch (ncols) {
                case 2: launch_db_hit_q8_1_ncols<false, 2>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 3: launch_db_hit_q8_1_ncols<false, 3>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 4: launch_db_hit_q8_1_ncols<false, 4>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 5: launch_db_hit_q8_1_ncols<false, 5>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 6: launch_db_hit_q8_1_ncols<false, 6>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 7: launch_db_hit_q8_1_ncols<false, 7>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
                case 8: launch_db_hit_q8_1_ncols<false, 8>(d_plan, xq8, d_act_scratch, d_act_q8_scratch, d_moe_out, k_used, n_embd, ffn_dim, situ_beta, situ_linear_beta); break;
            }
        }
    }

    // 3. Wait for CPU doorbell ack (if misses > 0) and merge CPU output onto d_moe_out
    inkling2_db_wait_merge_kernel<<<1, 256, 0, g_stream>>>(
        d_plan, d_bell, d_bell_out, d_moe_out, ncols * n_embd, watchdog_ns);
    CUDA_CHECK_LAST();
}

// -----------------------------------------------------------------------------
// Chunked prefill tiled causal GQA attention (attends before writing F16 KV)
// -----------------------------------------------------------------------------
template <int GQA_G, int BQ, int KVF = INKLING2_KV_F16>
__launch_bounds__(128, 2)
__global__ void inkling2_attn_prefill_gqa_kernel(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ r,
        const float * __restrict__ rel_bias,
        const float * __restrict__ sinks,
        const float * __restrict__ gate,
        const void * __restrict__ k_cache,
        const void * __restrict__ v_cache,
        const void * __restrict__ k_scale,
        const void * __restrict__ v_scale,
        float * __restrict__ out,
        int n_head,
        int n_head_kv,
        int n_rel,
        int n_extent,
        int kv_cap,
        int is_swa,
        int pos0,
        int ncols) {
    constexpr int HD = 128;
    constexpr int NW = 4;

    const int kv_h = (int)blockIdx.x;
    const int c0   = (int)blockIdx.y * BQ;
    if (kv_h >= n_head_kv || c0 >= ncols) return;
    const int nc   = min(BQ, ncols - c0);

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    const int pos_beg    = pos0 + c0;
    const int pos_end    = pos_beg + nc - 1;
    const int min_start  = (is_swa && pos_beg >= kv_cap) ? (pos_beg - kv_cap + 1) : 0;
    const int max_kv_len = (pos_end + 1) - min_start;

    const float inv_sqrt_d = 1.0f / sqrtf((float)HD);
    const __half *k_base = (const __half *)k_cache + (size_t)kv_h * kv_cap * HD;
    const __half *v_base = (const __half *)v_cache + (size_t)kv_h * kv_cap * HD;
    const int8_t *k_base_q8 = (const int8_t *)k_cache + (size_t)kv_h * kv_cap * HD;
    const __half *ks_base   = (const __half *)k_scale + (size_t)kv_h * kv_cap;
    const int8_t *v_base_q8 = (const int8_t *)v_cache + (size_t)kv_h * kv_cap * HD;
    const uint8_t *v_base_q4 = (const uint8_t *)v_cache + (size_t)kv_h * kv_cap * 64u;
    const __half *vs_base   = (const __half *)v_scale + (size_t)kv_h * kv_cap * ((KVF == INKLING2_KV_K8V4) ? 4u : 1u);
    const bool kv_cache_aligned = (KVF == INKLING2_KV_F16) && ((((uintptr_t)k_base | (uintptr_t)v_base) & 7u) == 0);
    const bool kv_in_aligned    = ((((uintptr_t)k | (uintptr_t)v) & 15u) == 0);

    __shared__ __align__(16) union {
        float q[BQ][GQA_G][HD];
        float o[GQA_G][NW][HD];
    } s_buf;
    __shared__ float s_R[BQ][GQA_G][32];
    __shared__ float s_sink[BQ][GQA_G];
    __shared__ float s_m[GQA_G][NW];
    __shared__ float s_l[GQA_G][NW];

    const int total_q4 = nc * GQA_G * 32;
    for (int idx = tid; idx < total_q4; idx += NW * 32) {
        const int c   = idx / (GQA_G * 32);
        const int rem = idx % (GQA_G * 32);
        const int g   = rem >> 5;
        const int l   = rem & 31;
        const int h   = kv_h * GQA_G + g;
        const float *qp = q + ((size_t)(c0 + c) * n_head + h) * HD + l * 4;
        float4 qv = (((uintptr_t)qp & 15u) == 0)
                    ? *(const float4 *)qp
                    : make_float4(qp[0], qp[1], qp[2], qp[3]);
        if constexpr (KVF != INKLING2_KV_F16) {
            wht128_warp_f4(qv.x, qv.y, qv.z, qv.w);
        }
        ((float4 *)s_buf.q[c][g])[l] = qv;
        s_R[c][g][l] = (l < n_rel) ? r[((size_t)(c0 + c) * n_head + h) * n_rel + l] : 0.0f;
    }
    for (int idx = tid; idx < nc * GQA_G; idx += NW * 32) {
        const int c = idx / GQA_G;
        const int g = idx % GQA_G;
        const int h = kv_h * GQA_G + g;
        s_sink[c][g] = sinks[(size_t)(c0 + c) * n_head + h];
    }
    __syncthreads();

    float m_w[BQ][GQA_G];
    float l_w[BQ][GQA_G];
    float o0[BQ][GQA_G], o1[BQ][GQA_G], o2[BQ][GQA_G], o3[BQ][GQA_G];

    const bool has_sink = (warp == 0);
#pragma unroll
    for (int c = 0; c < BQ; ++c) {
#pragma unroll
        for (int g = 0; g < GQA_G; ++g) {
            m_w[c][g] = has_sink ? 0.0f : -INFINITY;
            l_w[c][g] = has_sink ? 1.0f : 0.0f;
            o0[c][g]  = 0.0f;
            o1[c][g]  = 0.0f;
            o2[c][g]  = 0.0f;
            o3[c][g]  = 0.0f;
        }
    }

    for (int step = warp; step < max_kv_len; step += NW) {
        const int kv_pos = min_start + step;
        float k0, k1, k2, k3;
        float v0, v1, v2, v3;

        if (KVF != INKLING2_KV_F16 || kv_pos < pos0) {
            const int read_idx = is_swa ? (kv_pos % kv_cap) : kv_pos;
            if constexpr (KVF == INKLING2_KV_F16) {
                const size_t off   = (size_t)read_idx * HD + lane * 4;
                if (kv_cache_aligned) {
                    union { uint2 u; __half2 h[2]; } uk, uv;
                    uk.u = *(const uint2 *)(k_base + off);
                    uv.u = *(const uint2 *)(v_base + off);
                    const float2 kf0 = __half22float2(uk.h[0]);
                    const float2 kf1 = __half22float2(uk.h[1]);
                    const float2 vf0 = __half22float2(uv.h[0]);
                    const float2 vf1 = __half22float2(uv.h[1]);
                    k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
                    v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
                } else {
                    k0 = __half2float(k_base[off + 0]);
                    k1 = __half2float(k_base[off + 1]);
                    k2 = __half2float(k_base[off + 2]);
                    k3 = __half2float(k_base[off + 3]);
                    v0 = __half2float(v_base[off + 0]);
                    v1 = __half2float(v_base[off + 1]);
                    v2 = __half2float(v_base[off + 2]);
                    v3 = __half2float(v_base[off + 3]);
                }
            } else {
                kvq_read_q8_f4(k_base_q8 + (size_t)read_idx * HD, ks_base + read_idx, k0, k1, k2, k3);
                if constexpr (KVF == INKLING2_KV_Q8) {
                    kvq_read_q8_f4(v_base_q8 + (size_t)read_idx * HD, vs_base + read_idx, v0, v1, v2, v3);
                } else {
                    kvq_read_q4_f4(v_base_q4 + (size_t)read_idx * 64u, vs_base + (size_t)read_idx * 4u, v0, v1, v2, v3);
                }
            }
        } else {
            const int src_c     = kv_pos - pos0;
            const size_t kv_off = ((size_t)src_c * n_head_kv + kv_h) * HD + lane * 4;
            if (kv_in_aligned) {
                const float4 kf = *(const float4 *)(k + kv_off);
                const float4 vf = *(const float4 *)(v + kv_off);
                k0 = __half2float(__float2half(kf.x));
                k1 = __half2float(__float2half(kf.y));
                k2 = __half2float(__float2half(kf.z));
                k3 = __half2float(__float2half(kf.w));
                v0 = __half2float(__float2half(vf.x));
                v1 = __half2float(__float2half(vf.y));
                v2 = __half2float(__float2half(vf.z));
                v3 = __half2float(__float2half(vf.w));
            } else {
                k0 = __half2float(__float2half(k[kv_off + 0]));
                k1 = __half2float(__float2half(k[kv_off + 1]));
                k2 = __half2float(__float2half(k[kv_off + 2]));
                k3 = __half2float(__float2half(k[kv_off + 3]));
                v0 = __half2float(__float2half(v[kv_off + 0]));
                v1 = __half2float(__float2half(v[kv_off + 1]));
                v2 = __half2float(__float2half(v[kv_off + 2]));
                v3 = __half2float(__float2half(v[kv_off + 3]));
            }
        }

#pragma unroll
        for (int c = 0; c < BQ; ++c) {
            if (c < nc) {
                const int pos_c   = pos_beg + c;
                const int start_c = (is_swa && pos_c >= kv_cap) ? (pos_c - kv_cap + 1) : 0;
                if (kv_pos >= start_c && kv_pos <= pos_c) {
                    const int dist    = pos_c - kv_pos;
                    const bool use_rb = (dist < n_extent && lane < n_rel);
                    const float rb_w  = use_rb ? rel_bias[(size_t)dist * n_rel + lane] : 0.0f;

#pragma unroll
                    for (int g = 0; g < GQA_G; ++g) {
                        const float4 q4 = ((const float4 *)s_buf.q[c][g])[lane];
                        float kq_dot = q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3;
                        kq_dot = warp_reduce_sum_f(kq_dot);

                        const float r_val = s_R[c][g][lane];
                        float rb = use_rb ? (rb_w * r_val) : 0.0f;
                        rb = warp_reduce_sum_f(rb);

                        const float score  = kq_dot * inv_sqrt_d + rb - s_sink[c][g];
                        const float m_next = fmaxf(m_w[c][g], score);
                        const float alpha  = (l_w[c][g] > 0.0f) ? expf(m_w[c][g] - m_next) : 0.0f;
                        const float beta   = expf(score - m_next);

                        l_w[c][g] = fmaf(l_w[c][g], alpha, beta);
                        o0[c][g]  = fmaf(o0[c][g], alpha, __fmul_rn(beta, v0));
                        o1[c][g]  = fmaf(o1[c][g], alpha, __fmul_rn(beta, v1));
                        o2[c][g]  = fmaf(o2[c][g], alpha, __fmul_rn(beta, v2));
                        o3[c][g]  = fmaf(o3[c][g], alpha, __fmul_rn(beta, v3));
                        m_w[c][g] = m_next;
                    }
                }
            }
        }
    }

    __syncthreads();

    for (int c = 0; c < nc; ++c) {
#pragma unroll
        for (int g = 0; g < GQA_G; ++g) {
            if (lane == 0) {
                s_m[g][warp] = m_w[c][g];
                s_l[g][warp] = l_w[c][g];
            }
            ((float4 *)s_buf.o[g][warp])[lane] = make_float4(o0[c][g], o1[c][g], o2[c][g], o3[c][g]);
        }
        __syncthreads();

        if (warp < GQA_G) {
            const int g = warp;
            const int h = kv_h * GQA_G + g;
            float m_glob = -INFINITY;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (s_l[g][w] > 0.0f && s_m[g][w] > m_glob) {
                    m_glob = s_m[g][w];
                }
            }
            float l_glob = 0.0f;
            float4 o_glob = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (s_l[g][w] > 0.0f) {
                    const float sc = expf(s_m[g][w] - m_glob);
                    l_glob += s_l[g][w] * sc;
                    const float4 ow = ((const float4 *)s_buf.o[g][w])[lane];
                    o_glob.x += ow.x * sc;
                    o_glob.y += ow.y * sc;
                    o_glob.z += ow.z * sc;
                    o_glob.w += ow.w * sc;
                }
            }
            const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
            o_glob.x *= inv_l; o_glob.y *= inv_l; o_glob.z *= inv_l; o_glob.w *= inv_l;
            if constexpr (KVF != INKLING2_KV_F16) {
                wht128_warp_f4(o_glob.x, o_glob.y, o_glob.z, o_glob.w);
            }
            float *out_p = out + ((size_t)(c0 + c) * n_head + h) * HD + lane * 4;
            const float *gate_p = gate + ((size_t)(c0 + c) * n_head + h) * HD + lane * 4;
            const float4 gf = (((uintptr_t)gate_p & 15u) == 0)
                              ? *(const float4 *)gate_p
                              : make_float4(gate_p[0], gate_p[1], gate_p[2], gate_p[3]);
            float4 res;
            res.x = o_glob.x * (1.0f / (1.0f + expf(-gf.x)));
            res.y = o_glob.y * (1.0f / (1.0f + expf(-gf.y)));
            res.z = o_glob.z * (1.0f / (1.0f + expf(-gf.z)));
            res.w = o_glob.w * (1.0f / (1.0f + expf(-gf.w)));
            if (((uintptr_t)out_p & 15u) == 0) {
                *(float4 *)out_p = res;
            } else {
                out_p[0] = res.x; out_p[1] = res.y; out_p[2] = res.z; out_p[3] = res.w;
            }
        }
        if (c + 1 < nc) {
            __syncthreads();
        }
    }
}

template <int KVF>
static void inkling2_attn_prefill_q_launch(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        void        *d_k_cache,
        void        *d_v_cache,
        void        *d_k_scale,
        void        *d_v_scale,
        float       *d_out,
        int          n_head,
        int          n_kv,
        int          n_rel,
        int          n_extent,
        int          kv_cap,
        int          is_swa,
        int          pos0,
        int          ncols) {
    dim3 grid_kv((unsigned)n_kv, (unsigned)ncols, 1);
    inkling2_kv_write_q_kernel<KVF><<<grid_kv, 32, 0, g_stream>>>(
        d_k, d_v, d_k_cache, d_v_cache, d_k_scale, d_v_scale,
        n_kv, kv_cap, is_swa, pos0, nullptr, ncols);
    CUDA_CHECK_LAST();

    constexpr int BQ = 8;
    dim3 grid_attn((unsigned)n_kv, (unsigned)((ncols + BQ - 1) / BQ), 1);
    inkling2_attn_prefill_gqa_kernel<3, BQ, KVF><<<grid_attn, 128, 0, g_stream>>>(
        d_q, nullptr, nullptr, d_r, d_rel_bias, d_sinks, d_gate,
        d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out,
        n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, pos0, ncols);
    CUDA_CHECK_LAST();
}

void inkling2_attn_prefill_f32_kv(
        const float *d_q,
        const float *d_k,
        const float *d_v,
        const float *d_r,
        const float *d_rel_bias,
        const float *d_sinks,
        const float *d_gate,
        void        *d_k_cache,
        void        *d_v_cache,
        void        *d_k_scale,
        void        *d_v_scale,
        int          kv_type,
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
    const int eff = is_swa ? INKLING2_KV_F16 : kv_type;
    if (eff != INKLING2_KV_F16) {
        if (head_dim != 128 || n_rel > 32 || n_kv <= 0 || (n_head % n_kv) != 0 || (n_head / n_kv) != 3) {
            fprintf(stderr, "[INKLING2 GPU] prefill_f32_kv: unsupported shape\n");
            abort();
        }
        if (eff == INKLING2_KV_Q8) {
            inkling2_attn_prefill_q_launch<INKLING2_KV_Q8>(
                d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
                d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out,
                n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, pos0, ncols);
        } else {
            inkling2_attn_prefill_q_launch<INKLING2_KV_K8V4>(
                d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
                d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_out,
                n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, pos0, ncols);
        }
        return;
    }
    inkling2_attn_prefill_f32(
        d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
        d_k_cache, d_v_cache, d_out,
        n_head, n_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, pos0, ncols);
}

void inkling2_attn_prefill_f32(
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
    if ((is_swa && ncols > kv_cap) || head_dim != 128 || n_rel > 32 ||
        n_kv <= 0 || (n_head % n_kv) != 0 || (n_head / n_kv) != 3) {
        inkling2_attn_f32_ncols(
            d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
            d_k_cache, d_v_cache, d_out,
            n_head, n_kv, head_dim, n_rel, n_extent, kv_cap, is_swa, pos0, ncols);
        return;
    }

    constexpr int BQ = 8;
    dim3 grid_attn((unsigned)n_kv, (unsigned)((ncols + BQ - 1) / BQ), 1);
    inkling2_attn_prefill_gqa_kernel<3, BQ, INKLING2_KV_F16><<<grid_attn, 128, 0, g_stream>>>(
        d_q, d_k, d_v, d_r, d_rel_bias, d_sinks, d_gate,
        d_k_cache, d_v_cache, nullptr, nullptr, d_out,
        n_head, n_kv, n_rel, n_extent, kv_cap, is_swa, pos0, ncols);
    CUDA_CHECK_LAST();

    dim3 grid_kv((unsigned)n_kv, (unsigned)ncols, 1);
    inkling2_kv_write_f16_ncols_kernel<<<grid_kv, head_dim, 0, g_stream>>>(
        d_k, d_v, (__half *)d_k_cache, (__half *)d_v_cache,
        n_kv, head_dim, kv_cap, is_swa, pos0, ncols);
    CUDA_CHECK_LAST();
}
