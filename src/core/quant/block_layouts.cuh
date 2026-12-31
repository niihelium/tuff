#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace leanlab {
namespace quant {

// Shared GGML block layouts for CUDA dense/GEMV kernels (Q4_K / Q5_K / Q6_K / Q8_0).
constexpr int QK_K = 256;

struct __align__(2) BlkQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(BlkQ8_0) == 34, "BlkQ8_0 must be 34 bytes");

struct __align__(2) BlkQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(BlkQ4_K) == 144, "BlkQ4_K must be 144 bytes");

struct __align__(2) BlkQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(BlkQ5_K) == 176, "BlkQ5_K must be 176 bytes");

struct __align__(2) BlkQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlkQ6_K) == 210, "BlkQ6_K must be 210 bytes");

__device__ __forceinline__ float fp16_to_float(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

__device__ __forceinline__ int load_i32_2b(const void *p) {
    const uint16_t *h = reinterpret_cast<const uint16_t *>(p);
    return static_cast<int>(static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16));
}

__device__ __forceinline__ int load_i32_2b_cs(const void *p) {
    const uint16_t *h = reinterpret_cast<const uint16_t *>(p);
    return static_cast<int>(static_cast<uint32_t>(__ldcs(h)) |
                            (static_cast<uint32_t>(__ldcs(h + 1)) << 16));
}

} // namespace quant
} // namespace leanlab
