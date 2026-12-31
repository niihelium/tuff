// Fused vs unfused shared expert: raw-byte comparison for T=1..12 and per-layer latency.
// Build & run (from repo root):
//   nvcc -std=c++17 -O3 -arch=sm_86 --expt-relaxed-constexpr -Isrc tests/test_fused_shexp.cu src/kernels_sm86_dense.cu -o /tmp/test_fused_shexp && /tmp/test_fused_shexp
#include "kernels_sm86_dense.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace leanlab;

#define CK(e) do { cudaError_t r = (e); if (r != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(r), __LINE__); exit(1); } } while (0)

static std::mt19937 rng(7);

static void *upload(const void *h, size_t n) {
    void *d = nullptr;
    CK(cudaMalloc(&d, n));
    CK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice));
    return d;
}

static DevTensor q8_tensor(int in_dim, int out_dim) {
    std::vector<uint8_t> h((size_t)out_dim * (in_dim / 32) * 34);
    for (size_t b = 0; b < h.size(); b += 34) {
        const uint16_t d = 0x1000 + rng() % 0x0c00; // small positive fp16 scale
        memcpy(&h[b], &d, 2);
        for (int i = 2; i < 34; ++i) h[b + i] = (uint8_t)rng();
    }
    return {upload(h.data(), h.size()), QT_Q8_0, in_dim, out_dim};
}

static std::vector<float> randf(size_t n, float a) {
    std::uniform_real_distribution<float> u(-a, a);
    std::vector<float> v(n);
    for (auto &x : v) x = u(rng);
    return v;
}

int main() {
    constexpr int L = 40, TM = Q4_MAX_VERIFY_T; // 40 weight sets so L2 cannot hold them, as in the model
    DevTensor gate[L], up[L], down[L], ginp[L];
    for (int l = 0; l < L; ++l) {
        gate[l] = q8_tensor(Q4_N_EMBD, Q4_INTER);
        up[l]   = q8_tensor(Q4_N_EMBD, Q4_INTER);
        down[l] = q8_tensor(Q4_INTER, Q4_N_EMBD);
        auto w = randf(Q4_N_EMBD, 0.05f);
        ginp[l] = {upload(w.data(), w.size() * 4), QT_F32, Q4_N_EMBD, 1};
    }
    auto hx = randf((size_t)TM * Q4_N_EMBD, 2.0f);
    hx[5] = 40.0f;
    for (int i = 64; i < 96; ++i) hx[i] = 0.0f; // amax == 0 block
    float *x = (float *)upload(hx.data(), hx.size() * 4);

    DenseQ81Block *xq, *aq;
    float *sg, *su, *sd, *sdot, *out_old, *out_new, *sdot_new;
    const size_t out_bytes = (size_t)TM * Q4_N_EMBD * 4;
    CK(cudaMalloc(&xq, TM * (Q4_HC_DIM / 32) * sizeof(DenseQ81Block)));
    CK(cudaMalloc(&aq, TM * (Q4_INTER / 32) * sizeof(DenseQ81Block)));
    CK(cudaMalloc(&sg, TM * Q4_INTER * 4));
    CK(cudaMalloc(&su, TM * Q4_INTER * 4));
    CK(cudaMalloc(&sd, out_bytes));
    CK(cudaMalloc(&sdot, TM * 4));
    CK(cudaMalloc(&sdot_new, TM * 4));
    CK(cudaMalloc(&out_old, out_bytes));
    CK(cudaMalloc(&out_new, out_bytes));

    auto quant_x = [&](int T) { dense_quant_q8_1(x, xq, Q4_N_EMBD, T, 0); };
    auto run_old = [&](int l, int T) {
        dense_gemv(gate[l], x, xq, sg, T, 0);
        dense_gemv(up[l], x, xq, su, T, 0);
        dense_swiglu_shexp_set(sg, su, sg, Q4_INTER, T, 0);
        dense_gemv(ginp[l], x, xq, sdot, T, 0);
        dense_quant_q8_1(sg, aq, Q4_INTER, T, 0); // engine reuses d_xq8 here; separate so xq survives
        dense_gemv(down[l], sg, aq, sd, T, 0);
        dense_shexp_set_block_out(sd, sdot, out_old, T, 0);
    };
    auto run_new = [&](int l, int T) {
        if (!dense_shexp_fused(gate[l], up[l], ginp[l], down[l], x, xq,
                               reinterpret_cast<DenseQ81Block *>(su), sdot_new, out_new, T, 0)) {
            printf("fused path not taken (TUFF_FUSED_SHEXP=0?)\n");
            exit(1);
        }
    };

    int bad = 0;
    std::vector<uint8_t> a(out_bytes), b(out_bytes);
    for (int T = 1; T <= TM; ++T) {
        for (int l = 0; l < L; l += 7) {
            CK(cudaMemset(out_old, 0xAB, out_bytes));
            CK(cudaMemset(out_new, 0xCD, out_bytes));
            quant_x(T);
            run_old(l, T);
            run_new(l, T);
            const size_t n = (size_t)T * Q4_N_EMBD * 4;
            CK(cudaMemcpy(a.data(), out_old, n, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), out_new, n, cudaMemcpyDeviceToHost));
            const bool o = memcmp(a.data(), b.data(), n) == 0;
            float s0[TM], s1[TM];
            CK(cudaMemcpy(s0, sdot, T * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s1, sdot_new, T * 4, cudaMemcpyDeviceToHost));
            bool finite = true;
            for (int i = 0; i < T * Q4_N_EMBD; ++i) {
                float v; memcpy(&v, &a[i * 4], 4);
                finite &= (v - v) == 0.0f;
            }
            if (!o || memcmp(s0, s1, T * 4) || !finite) {
                printf("MISMATCH T=%d l=%d out=%d finite=%d\n", T, l, o, finite);
                ++bad;
            }
        }
    }
    printf("bitwise T=1..%d: %s\n", TM, bad ? "FAIL" : "PASS");

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int T : {1, 2, 3, 4, 8, 12}) {
        quant_x(T);
        float us[2];
        for (int rep = 0; rep < 2; ++rep) { // first pass warms up
            for (int which = 0; which < 2; ++which) {
                CK(cudaEventRecord(e0));
                for (int i = 0; i < 10 * L; ++i) which ? run_new(i % L, T) : run_old(i % L, T);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                us[which] = ms * 1000.0f / (10 * L);
            }
        }
        printf("T=%-2d per-layer: old %7.2f us  fused %7.2f us  (%.2fx)\n", T, us[0], us[1], us[0] / us[1]);
    }
    return bad != 0;
}
