#pragma once
#include <cstdint>

// Int8 tensor-core helpers (sm_80+). Fragment layout (PTX ISA, mma.m16n8k32 .s8), i = lane / 4, s = lane % 4:
//   A (16 rows x 32): a0 = row i, bytes 4s..4s+3;  a1 = row i + 8, same bytes;  a2, a3 = same rows, bytes + 16
//   B (32 x 8 cols):  b0 = col i, bytes 4s..4s+3;  b1 = bytes + 16
//   C (16 x 8):       c0, c1 = row i, cols 2s, 2s + 1;  c2, c3 = row i + 8
namespace leanlab {
namespace ops {

// Bits of 1.5 * 2^23. Accumulating |sum| < 2^22 on top of them gives the float 1.5 * 2^23 + sum exactly,
// which saves the slow I2F per element.
inline constexpr int kMmaBias = 0x4B400000;

__device__ __forceinline__ float mma_f32(int biased) {
    return __int_as_float(biased) - 12582912.0f;
}

__device__ __forceinline__ void mma_m16n8k32_biased(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kMmaBias));
}

// Half of the above along k: a0, a1, b0 only.
__device__ __forceinline__ void mma_m16n8k16_biased(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(kMmaBias));
}

// Non-blocking 16-byte copy, both addresses 16-byte aligned. Readable by the block after cp_async_wait + __syncthreads.
__device__ __forceinline__ void cp_async16(void *shared, const void *global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                 "r"(static_cast<uint32_t>(__cvta_generic_to_shared(shared))), "l"(global));
}
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_all;" ::); }

} // namespace ops
} // namespace leanlab
