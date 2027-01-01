// TUFF_WIDE_T=0 vs 1: raw-byte comparison of dense_gemv, the fused shared expert and grouped MoE hits for T=1..12,
// plus router latency. The flag is read once per process, so the test runs itself once per setting.
// Build & run (from repo root, after cmake --build build):
//   nvcc -std=c++17 -O3 -arch=sm_86 --expt-relaxed-constexpr -Isrc tests/test_wide_t.cu build/libtuff_core.a -lcuda -lpthread -o /tmp/test_wide_t && /tmp/test_wide_t PACK_DIR
#include "kernels_sm86_dense.cuh"
#include "kernels_sm86_moe.cuh"
#include "pack_format.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace leanlab;
#define CK(e) do { cudaError_t r = (e); if (r != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(r), __LINE__); exit(1); } } while (0)

static std::mt19937 rng(7);
static constexpr int TM = Q4_MAX_VERIFY_T;
static FILE *out_f;

template <class T> static T *dev(size_t n, const void *h = nullptr) {
    T *d = nullptr;
    CK(cudaMalloc(&d, n * sizeof(T)));
    if (h) CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice)); else CK(cudaMemset(d, 0, n * sizeof(T)));
    return d;
}
static std::vector<float> randf(size_t n, float a) {
    std::uniform_real_distribution<float> u(-a, a);
    std::vector<float> v(n);
    for (auto &x : v) x = u(rng);
    return v;
}
static void dump(const float *d, size_t n) {
    std::vector<float> h(n);
    CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
    for (float v : h) if (!(v - v == 0.0f)) { printf("non-finite output\n"); exit(1); }
    fwrite(h.data(), 4, n, out_f);
}
// Random weights with a small valid scale in every block.
static DevTensor tensor(uint32_t qt, int in, int out) {
    std::vector<uint8_t> h;
    if (qt == QT_F32) {
        auto w = randf((size_t)in * out, 0.05f);
        h.assign((uint8_t *)w.data(), (uint8_t *)(w.data() + w.size()));
    } else {
        const size_t bs = qt == QT_BF16 ? 2 : qt == QT_Q8_0 ? 34 : 210, per = qt == QT_BF16 ? 1 : qt == QT_Q8_0 ? 32 : 256;
        h.resize((size_t)out * (in / per) * bs);
        for (size_t b = 0; b < h.size(); b += bs) {
            for (size_t i = 0; i < bs; ++i) h[b + i] = (uint8_t)rng();
            const uint16_t d = qt == QT_BF16 ? (0x3c00 + rng() % 0x100) | (rng() & 0x8000) : 0x1000 + rng() % 0x0c00;
            memcpy(&h[b + (qt == QT_Q6_K ? 208 : 0)], &d, 2);
        }
    }
    DevTensor t{};
    t.dev = dev<uint8_t>(h.size(), h.data());
    t.qtype = qt; t.in_dim = in; t.out_dim = out;
    return t;
}

static int child(const char *pack, const char *path) {
    out_f = fopen(path, "wb");
    auto hx = randf((size_t)TM * Q4_HC_DIM, 2.0f);
    float *x = dev<float>(hx.size(), hx.data());
    float *y = dev<float>((size_t)TM * 20000);
    auto *q8 = dev<DenseQ81Block>(TM * (Q4_HC_DIM / 32) * 2);
    const struct { uint32_t qt; int in, out; } cs[] = {
        {QT_F32, Q4_N_EMBD, Q4_N_EXPERTS}, {QT_F32, Q4_N_EMBD, 1}, {QT_BF16, Q4_N_EMBD, 1030},
        {QT_Q8_0, Q4_N_EMBD, Q4_INTER}, {QT_Q8_0, Q4_N_EMBD, 2050}, {QT_Q6_K, Q4_N_EMBD, 1030}, {QT_Q6_K, Q4_N_EMBD, 20000}};
    for (auto &c : cs) {
        const DevTensor W = tensor(c.qt, c.in, c.out);
        for (int T = 1; T <= TM; ++T) {
            dense_quant_q8_1(x, q8, c.in, T, 0);
            dense_gemv(W, x, q8, y, T, 0);
            dump(y, (size_t)T * c.out);
        }
        CK(cudaFree((void *)W.dev));
    }
    {
        const DevTensor g = tensor(QT_Q8_0, Q4_N_EMBD, Q4_INTER), u = tensor(QT_Q8_0, Q4_N_EMBD, Q4_INTER),
                        d = tensor(QT_Q8_0, Q4_INTER, Q4_N_EMBD), gi = tensor(QT_F32, Q4_N_EMBD, 1);
        auto *aq = dev<DenseQ81Block>(TM * (Q4_INTER / 32));
        float *dot = dev<float>(TM);
        for (int T = 1; T <= TM; ++T) {
            dense_quant_q8_1(x, q8, Q4_N_EMBD, T, 0);
            if (!dense_shexp_fused(g, u, gi, d, x, q8, aq, dot, y, T, 0)) { printf("fused path off\n"); return 1; }
            dump(y, (size_t)T * Q4_N_EMBD);
            dump(dot, T);
        }
    }
    FILE *f = fopen((std::string(pack) + "/experts_gpu.q4p").c_str(), "rb");
    static ExpertsGPUHeader h;
    if (!f || fread(&h, sizeof(h), 1, f) != 1) { printf("cannot read pack\n"); return 1; }
    std::set<std::tuple<uint32_t, uint32_t, uint32_t>> seen;
    constexpr int U = 16;
    auto *mq = dev<MoeQ81Block>(TM * (Q4_N_EMBD / 32));
    auto *maq = dev<MoeQ81Block>((size_t)U * TM * (Q4_INTER / 32));
    float *act = dev<float>((size_t)U * TM * Q4_INTER);
    for (uint32_t il = 0; il < h.n_layers; ++il) {
        const LayerExpDescGPU &D = h.layers[il];
        if (!seen.insert({D.gate_qtype, D.up_qtype, D.down_qtype}).second) continue;
        std::vector<uint8_t> e((size_t)U * D.slot_bytes);
        fseeko(f, (off_t)(D.file_offset + (rng() % (Q4_N_EXPERTS - U)) * (size_t)D.slot_bytes), SEEK_SET);
        if (fread(e.data(), 1, e.size(), f) != e.size()) { printf("short read\n"); return 1; }
        uint8_t *de = dev<uint8_t>(e.size(), e.data());
        const uint8_t *gu[U], *dn[U];
        for (int i = 0; i < U; ++i) { gu[i] = de + i * (size_t)D.slot_bytes; dn[i] = gu[i] + D.gu_slot_bytes; }
        auto **dgu = dev<const uint8_t *>(U, gu), **ddn = dev<const uint8_t *>(U, dn);
        for (int T = 1; T <= TM; ++T) {
            uint32_t m[U];
            auto w = randf((size_t)U * T, 0.5f);
            for (auto &v : m) v = (rng() % ((1u << T) - 1)) + 1;
            auto *dm = dev<uint32_t>(U, m);
            float *dw = dev<float>(w.size(), w.data());
            CK(cudaMemset(y, 0, (size_t)T * Q4_N_EMBD * 4));
            moe_launch_quant_q8_1(x, mq, Q4_N_EMBD, T, 0);
            moe_launch_grouped_hits(D, dgu, ddn, dm, dw, mq, x, act, maq, y, U, T, 0);
            dump(y, (size_t)T * Q4_N_EMBD);
            CK(cudaFree(dm)); CK(cudaFree(dw));
        }
        CK(cudaFree(de));
        printf("moe layer %u qt=%u/%u/%u\n", il, D.gate_qtype, D.up_qtype, D.down_qtype);
    }
    fclose(f);
    fclose(out_f);

    std::vector<DevTensor> R; // 40 routers (80 MiB), so L2 cannot hold them
    for (int l = 0; l < 40; ++l) R.push_back(tensor(QT_F32, Q4_N_EMBD, Q4_N_EXPERTS));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    printf("router us/layer:");
    for (int T : {1, 4, 5, 6, 8, 12}) {
        float ms = 0;
        for (int rep = 0; rep < 2; ++rep) {
            CK(cudaEventRecord(e0));
            for (int i = 0; i < 2000; ++i) dense_gemv(R[i % 40], x, nullptr, y, T, 0);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms, e0, e1));
        }
        printf("  T%d %.1f", T, ms / 2);
    }
    printf("\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3) return child(argv[1], argv[2]);
    if (argc != 2) { printf("usage: %s PACK_DIR\n", argv[0]); return 2; }
    const std::string o = "/tmp/test_wide_t." + std::to_string(rng());
    for (const char *v : {"0", "1"}) {
        printf("TUFF_WIDE_T=%s\n", v);
        fflush(stdout);
        setenv("TUFF_WIDE_T", v, 1);
        if (system(("'" + std::string(argv[0]) + "' '" + argv[1] + "' " + o + v).c_str()) != 0) return 1;
    }
    const int rc = system(("cmp " + o + "0 " + o + "1 && wc -c " + o + "0").c_str());
    remove((o + "0").c_str()); remove((o + "1").c_str());
    printf("bitwise T=1..%d: %s\n", TM, rc ? "FAIL" : "PASS");
    return rc != 0;
}
