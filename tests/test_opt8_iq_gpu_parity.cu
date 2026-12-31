// Opt 8 synthetic GPU correctness test for the new IQ3_S / IQ4_XS / IQ4_NL
// CUDA helper implementations against the host reference in iq_host_dequant.hpp.
//
// Build & run (from repo root):
//   nvcc -std=c++17 -O3 -arch=sm_86 --expt-relaxed-constexpr -Isrc \
//        tests/test_opt8_iq_gpu_parity.cu -o /tmp/test_opt8_iq_gpu_parity && \
//   /tmp/test_opt8_iq_gpu_parity
#include "kernels_sm86_moe.cu"
#include "iq_host_dequant.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace leanlab;

#define CK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { \
    printf("CUDA %s line %d\n", cudaGetErrorString(r_), __LINE__); exit(1); } } while (0)

namespace leanlab {

__device__ __forceinline__ float iq_test_fp16_at(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    const __half hh = *reinterpret_cast<const __half *>(&h);
    return __half2float(hh);
}

// Exhaustive IQ3_S helper check: 512 grid entries x 256 sign bytes x 2 qh parities.
__global__ void k_iq3s_exhaustive(uint32_t *out, int n) {
    __shared__ uint32_t s_grid[512];
    iq3s_load_shared<256>(s_grid, static_cast<int>(threadIdx.x));
    __syncthreads();
    const int id = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (id >= n) return;
    const int idx = id & 511;
    const int sign = (id >> 9) & 255;
    const int qh_bit = (id >> 17) & 1;
    const uint8_t qs_byte = static_cast<uint8_t>(idx & 255);
    const uint8_t qh_byte = static_cast<uint8_t>(((idx >> 8) & 1) << qh_bit);
    out[id] = iq3s_code_word(s_grid, qs_byte, qh_byte, qh_bit, static_cast<uint8_t>(sign));
}

// Exhaustive per-nibble IQ4 helper check: 16^4 low-nibble combinations, plus
// the high nibbles simultaneously carrying the bitwise complement values.
__global__ void k_iq4_exhaustive(uint32_t *out_lo, uint32_t *out_hi, int n) {
    const int id = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (id >= n) return;
    uint32_t qs_lo = 0, qs_hi = 0;
    for (int c = 0; c < 4; ++c) {
        const uint32_t n0 = (static_cast<uint32_t>(id) >> (4 * c)) & 15u;
        const uint32_t n1 = 15u - n0;
        qs_lo |= n0 << (8 * c);
        qs_hi |= (n0 | (n1 << 4)) << (8 * c);
    }
    out_lo[id] = iq4_nibble_word<0>(qs_lo);
    out_hi[id] = iq4_nibble_word<1>(qs_hi);
}

// Full GGML-layout row dequant using the new helpers (host iq_host_dequant.hpp
// layout), for synthetic-row parity with 0 NaNs / exact / rel_l2 < 1e-6.
__global__ void k_dequant_iq3s(const uint8_t *base, int n, int row, float *out) {
    __shared__ uint32_t s_grid[512];
    iq3s_load_shared<256>(s_grid, static_cast<int>(threadIdx.x));
    __syncthreads();
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (tid >= n) return;
    const int nb = n / 256;
    const int b = tid / 256;
    const int off = tid % 256; // element within 256-block
    const int i = off / 4;     // 4-element grid codeword index
    const int jj = off & 3;
    const uint8_t *p = base + static_cast<size_t>(row) * static_cast<size_t>(nb) * 110
                     + static_cast<size_t>(b) * 110;
    const uint8_t *qs = p + 2, *qh = p + 66, *signs = p + 74, *scales = p + 106;
    const float d = iq_test_fp16_at(p);
    const int sc = (i / 8) & 1 ? scales[i / 16] >> 4 : scales[i / 16] & 15;
    const float db = d * static_cast<float>(1 + 2 * sc);
    const uint32_t w = iq3s_code_word(s_grid, qs[i], qh[i / 8], i & 7, signs[i / 2]);
    const int8_t v = static_cast<int8_t>((w >> (8 * jj)) & 0xFFu);
    out[tid] = db * static_cast<float>(v);
}

__global__ void k_dequant_iq4xs(const uint8_t *base, int n, int row, float *out) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (tid >= n) return;
    const int nb = n / 256;
    const int b = tid / 256;
    const int e = tid % 256;          // element within 256-block
    const int s = e / 32;             // sub-block 0..7
    const int jj = e % 32;            // element within sub-block
    const uint8_t *p = base + static_cast<size_t>(row) * static_cast<size_t>(nb) * 136
                     + static_cast<size_t>(b) * 136;
    const float d = iq_test_fp16_at(p);
    uint16_t scales_h;
    memcpy(&scales_h, p + 2, 2);
    const int ls = ((p[4 + s / 2] >> (4 * (s % 2))) & 15) | (((scales_h >> (2 * s)) & 3) << 4);
    const float dl = d * static_cast<float>(ls - 32);
    const uint8_t *qs = p + 8 + 16 * s;
    const int byte_idx = jj & 15;
    const int word = byte_idx / 4;
    const int lane4 = byte_idx & 3;
    const uint32_t qs4 = static_cast<uint32_t>(qs[4 * word]) |
                         (static_cast<uint32_t>(qs[4 * word + 1]) << 8) |
                         (static_cast<uint32_t>(qs[4 * word + 2]) << 16) |
                         (static_cast<uint32_t>(qs[4 * word + 3]) << 24);
    const uint32_t w = (jj < 16) ? iq4_nibble_word<0>(qs4) : iq4_nibble_word<1>(qs4);
    const int8_t v = static_cast<int8_t>((w >> (8 * lane4)) & 0xFFu);
    out[tid] = dl * static_cast<float>(v);
}

__global__ void k_dequant_iq4nl(const uint8_t *base, int n, int row, float *out) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (tid >= n) return;
    const int nb = n / 32;
    const int b = tid / 32;
    const int jj = tid % 32;
    const uint8_t *p = base + static_cast<size_t>(row) * static_cast<size_t>(nb) * 18
                     + static_cast<size_t>(b) * 18;
    const float d = iq_test_fp16_at(p);
    const uint8_t *qs = p + 2;
    const int byte_idx = jj & 15;
    const int word = byte_idx / 4;
    const int lane4 = byte_idx & 3;
    const uint32_t qs4 = static_cast<uint32_t>(qs[4 * word]) |
                         (static_cast<uint32_t>(qs[4 * word + 1]) << 8) |
                         (static_cast<uint32_t>(qs[4 * word + 2]) << 16) |
                         (static_cast<uint32_t>(qs[4 * word + 3]) << 24);
    const uint32_t w = (jj < 16) ? iq4_nibble_word<0>(qs4) : iq4_nibble_word<1>(qs4);
    const int8_t v = static_cast<int8_t>((w >> (8 * lane4)) & 0xFFu);
    out[tid] = d * static_cast<float>(v);
}

} // namespace leanlab

static std::mt19937 rng(2025);
static unsigned long g_nan = 0, g_exact_bad = 0;
static double g_l2_err = 0.0, g_l2_ref = 0.0;

static void compare_floats(const std::vector<float> &got, const std::vector<float> &ref,
                           const char *what) {
    unsigned long bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++g_nan; ++bad; continue; }
        if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) ++bad;
        const double e = static_cast<double>(got[i]) - ref[i];
        g_l2_err += e * e;
        g_l2_ref += static_cast<double>(ref[i]) * ref[i];
    }
    if (bad) {
        printf("  %s: %lu non-exact values\n", what, bad);
        g_exact_bad += bad;
    }
}

static int helper_exhaustive() {
    // --- IQ3_S: 512 * 256 * 2 cases ---
    const int n3 = 512 * 256 * 2;
    uint32_t *d_out = nullptr;
    CK(cudaMalloc(&d_out, n3 * sizeof(uint32_t)));
    k_iq3s_exhaustive<<<(n3 + 255) / 256, 256>>>(d_out, n3);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> got(n3);
    CK(cudaMemcpy(got.data(), d_out, n3 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_out));
    unsigned long bad3 = 0;
    for (int id = 0; id < n3; ++id) {
        const int idx = id & 511;
        const int sign = (id >> 9) & 255;
        const int qh_bit = (id >> 17) & 1;
        const uint32_t grid = kIq3sGrid[idx];
        const int sbase = (qh_bit & 1) * 4;
        uint32_t exp = 0;
        for (int j = 0; j < 4; ++j) {
            uint32_t v = (grid >> (8 * j)) & 0xFFu;
            if ((sign >> (sbase + j)) & 1) v = (0u - v) & 0xFFu;
            exp |= v << (8 * j);
        }
        if (got[id] != exp) ++bad3;
    }

    // --- IQ4 helpers: 16^4 low + high combinations ---
    const int n4 = 1 << 16;
    uint32_t *d_lo = nullptr, *d_hi = nullptr;
    CK(cudaMalloc(&d_lo, n4 * sizeof(uint32_t)));
    CK(cudaMalloc(&d_hi, n4 * sizeof(uint32_t)));
    k_iq4_exhaustive<<<(n4 + 255) / 256, 256>>>(d_lo, d_hi, n4);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> lo(n4), hi(n4);
    CK(cudaMemcpy(lo.data(), d_lo, n4 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hi.data(), d_hi, n4 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_lo));
    CK(cudaFree(d_hi));
    unsigned long bad4 = 0;
    for (int id = 0; id < n4; ++id) {
        uint32_t exp_lo = 0, exp_hi = 0;
        for (int c = 0; c < 4; ++c) {
            const uint32_t n0 = (static_cast<uint32_t>(id) >> (4 * c)) & 15u;
            const uint32_t n1 = 15u - n0;
            exp_lo |= static_cast<uint32_t>(static_cast<uint8_t>(kIq4Values[n0])) << (8 * c);
            exp_hi |= static_cast<uint32_t>(static_cast<uint8_t>(kIq4Values[n1])) << (8 * c);
        }
        if (lo[id] != exp_lo || hi[id] != exp_hi) ++bad4;
    }
    printf("helpers: IQ3_S exhaustive (%d cases) bad=%lu; IQ4_NL/XS nibble LUT (%d cases) bad=%lu\n",
           n3, bad3, n4, bad4);
    return (bad3 || bad4) ? 1 : 0;
}

static const uint16_t kSafeHalf[] = {
    0x2800, 0x2C00, 0x3000, 0x3400, 0x3800, 0x3A00, 0x3C00, 0x2E00,
};

template <int TYPE>
static void make_row(std::vector<uint8_t> &row, int n, int nr) {
    const int bs = TYPE == 0 ? 110 : TYPE == 1 ? 136 : 18;
    const int nb = n / (TYPE == 0 ? 256 : TYPE == 1 ? 256 : 32);
    row.resize(static_cast<size_t>(nr) * nb * bs);
    for (auto &x : row) x = static_cast<uint8_t>(rng());
    for (int r = 0; r < nr; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t *p = row.data() + (static_cast<size_t>(r) * nb + b) * bs;
            const uint16_t h = kSafeHalf[rng() % (sizeof(kSafeHalf) / sizeof(kSafeHalf[0]))];
            std::memcpy(p, &h, 2);
        }
    }
}

template <int TYPE>
static void run_dequant_parity(const char *name, int n, int nr,
                               void (*host_ref)(const uint8_t *, int, int64_t, float *)) {
    std::vector<uint8_t> hrow;
    make_row<TYPE>(hrow, n, nr);
    const size_t nb_bytes = hrow.size() / nr;
    uint8_t *drow = nullptr;
    float *dout = nullptr;
    CK(cudaMalloc(&drow, hrow.size()));
    CK(cudaMemcpy(drow, hrow.data(), hrow.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dout, static_cast<size_t>(n) * sizeof(float)));
    std::vector<float> got(n), ref(n);
    for (int r = 0; r < nr; ++r) {
        if (TYPE == 0) k_dequant_iq3s<<<(n + 255) / 256, 256>>>(drow, n, r, dout);
        else if (TYPE == 1) k_dequant_iq4xs<<<(n + 255) / 256, 256>>>(drow, n, r, dout);
        else k_dequant_iq4nl<<<(n + 255) / 256, 256>>>(drow, n, r, dout);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got.data(), dout, static_cast<size_t>(n) * sizeof(float),
                      cudaMemcpyDeviceToHost));
        host_ref(hrow.data() + static_cast<size_t>(r) * nb_bytes, n, 0, ref.data());
        compare_floats(got, ref, name);
    }
    CK(cudaFree(drow));
    CK(cudaFree(dout));
    printf("dequant parity %s: %d rows x %d values compared\n", name, nr, n);
}

int main() {
    int bad = helper_exhaustive();
    run_dequant_parity<0>("IQ3_S", 2048, 12, dequant_iq3_s_row);
    run_dequant_parity<1>("IQ4_XS", 2048, 12, dequant_iq4_xs_row);
    run_dequant_parity<2>("IQ4_NL", 2048, 12, dequant_iq4_nl_row);
    const double rel_l2 = g_l2_ref > 0.0 ? std::sqrt(g_l2_err / g_l2_ref) : 0.0;
    printf("GPU IQ helper parity: nans=%lu non_exact=%lu rel_l2=%.3e -> %s\n",
           g_nan, g_exact_bad, rel_l2,
           (!bad && g_nan == 0 && g_exact_bad == 0 && rel_l2 < 1e-6) ? "PASS" : "FAIL");
    return (bad || g_nan || g_exact_bad || !(rel_l2 < 1e-6)) ? 1 : 0;
}
