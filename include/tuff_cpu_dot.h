#ifndef TUFF_CPU_DOT_H
#define TUFF_CPU_DOT_H

// Shared AVX2 CPU dot / quantize kernels used by the MoE expert-miss paths. See src/tuff_cpu_dot.c.

#include <stdint.h>
#include "ggml_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Host mirror of block_q8_1_c (36 bytes): d (fp16), sum (fp16), 32 int8 quants.
typedef struct { uint16_t d; uint16_t s; int8_t qs[32]; } tuff_q8_1_t;

// NVFP4 block layout (kept local to avoid coupling to ggml_types.h edits).
#define INK_GGML_TYPE_NVFP4 40
#define INK_QK_NVFP4        64
#define INK_QK_NVFP4_SUB    16
#define INK_NVFP4_NSUB      (INK_QK_NVFP4 / INK_QK_NVFP4_SUB)

typedef struct {
    uint8_t d[INK_NVFP4_NSUB];       // UE4M3 scales (4 bytes, 1 per 16-element sub-block)
    uint8_t qs[INK_QK_NVFP4 / 2];    // packed 4-bit E2M1 nibbles (32 bytes = 64 weights)
} ink_block_nvfp4_t;
GGML_STATIC_ASSERT(sizeof(ink_block_nvfp4_t) == 36, "wrong nvfp4 block size/padding");

#ifndef __CUDACC__   // lfm25_cpu_expert.h reaches nvcc translation units
#include <immintrin.h>
static inline float h2f_c(uint16_t h) { return _cvtsh_ss(h); }
#endif

extern const int8_t g_kvalues_fp4[16];
extern float g_ue4m3_lut[256];
void ensure_ue4m3_lut(void);   // fills g_ue4m3_lut once; call before any NVFP4 use
int cpu_nta_enabled(void);     // INKLING2_CPU_NTA

// One Q4_K or Q6_K row (type = GGML_TYPE_Q4_K / GGML_TYPE_Q6_K) x nblk*8 Q8_1 blocks, GPU-lane-exact.
float tuff_row_dot_q4k_q8_1(int type, const void *row, const tuff_q8_1_t *y, int nblk);

void quantize_row_q8_0_avx2(const float *x, block_q8_0 *y, int n);

float row_dot_q8_0_q8_0_avx2(const block_q8_0 *row, const block_q8_0 *xq8, int nblk);
void row_dot_q8_0_q8_0_2rows_avx2(const block_q8_0 *row0, const block_q8_0 *row1, const block_q8_0 *xq8,
                                  int nblk, float *out0, float *out1);
void row_dot_q8_0_q8_0_mcols_avx2(const block_q8_0 *row, const block_q8_0 *const *xq8_ptrs, int m,
                                  int nblk, float *outs);

float row_dot_nvfp4_q8_0_avx2(const ink_block_nvfp4_t *row, const block_q8_0 *xq8, int nblk);
void row_dot_nvfp4_q8_0_2rows_avx2(const ink_block_nvfp4_t *row0, const ink_block_nvfp4_t *row1,
                                   const block_q8_0 *xq8, int nblk, float *out0, float *out1);
void row_dot_nvfp4_q8_0_mcols_avx2(const ink_block_nvfp4_t *row, const block_q8_0 *const *xq8_ptrs, int m,
                                   int nblk, float *outs);

#ifdef __cplusplus
}
#endif
#endif
