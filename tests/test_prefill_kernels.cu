// Fast prefill kernels (TUFF_PF_*_FAST / BIGTILE) against the kernels they replace, on random data. No model needed.
// Build & run (from repo root, after building tuff):
//   nvcc -std=c++17 -O3 -arch=sm_86 --expt-relaxed-constexpr -Isrc tests/test_prefill_kernels.cu build/libtuff_core.a -lcuda -lpthread -o /tmp/test_prefill_kernels && /tmp/test_prefill_kernels
#include "kernels_gdn_qsa.cuh"
#include "kernels_sm86_dense.cuh"
#include "kernels_sm86_moe.cuh"
#include "core/runtime/env_flags.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
using namespace leanlab;

static std::mt19937 rng(1);
static bool pass = true;
static cudaStream_t S;

template <typename F>
static double best_ms(F f) {
    double best = 1e9;
    for (int i = 0; i < 5; ++i) {
        cudaStreamSynchronize(S);
        const auto t0 = std::chrono::steady_clock::now();
        f();
        cudaStreamSynchronize(S);
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

// Random blocks: any byte pattern is a valid quantized value, only the fp16 scales must be finite.
static std::vector<uint8_t> random_weights(uint32_t qt, int in, int out) {
    const size_t bytes = q4_ggml_row_bytes(qt, in) * out;
    std::vector<uint8_t> w(bytes);
    for (auto &b : w) b = (uint8_t)rng();
    std::normal_distribution<float> nd;
    auto scale = [&](size_t off) { const uint16_t h = 0x1000 | (rng() & 0x0bff); memcpy(&w[off], &h, 2); };
    if (qt == QT_Q8_0) for (size_t o = 0; o < bytes; o += 34) scale(o);
    if (qt == QT_Q4_K) for (size_t o = 0; o < bytes; o += 144) { scale(o + 140); scale(o + 142); scale(o); scale(o + 2); }
    if (qt == QT_F32) for (size_t o = 0; o < bytes; o += 4) { const float f = nd(rng); memcpy(&w[o], &f, 4); }
    if (qt == QT_BF16) for (size_t o = 0; o < bytes; o += 2) { const float f = nd(rng); memcpy(&w[o], (const uint8_t *)&f + 2, 2); }
    return w;
}

static void dense(const char *name, uint32_t qt, int in, int out, int T, bool exact, const char *flag = runtime::kEnvPfDenseFast) {
    std::vector<uint8_t> hw = random_weights(qt, in, out);
    std::vector<float> hx((size_t)T * in), y[2];
    std::normal_distribution<float> nd;
    for (float &v : hx) v = nd(rng);
    DevTensor W{};
    void *dw; float *dx, *dy; DenseQ81Block *dq;
    cudaMalloc(&dw, hw.size()); cudaMalloc(&dx, hx.size() * 4);
    cudaMalloc(&dy, (size_t)T * out * 4); cudaMalloc(&dq, (size_t)T * (in / 32) * sizeof(DenseQ81Block));
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    W.dev = dw; W.qtype = qt; W.in_dim = in; W.out_dim = out;
    dense_quant_q8_1(dx, dq, in, T, S);
    double ms[2];
    for (int fast = 0; fast < 2; ++fast) {
        setenv(flag, fast ? "1" : "0", 1);
        cudaMemset(dy, 0xff, (size_t)T * out * 4);
        ms[fast] = best_ms([&] { dense_gemv_prefill(W, dx, qt == QT_Q8_0 ? dq : nullptr, dy, T, S); });
        y[fast].resize((size_t)T * out);
        cudaMemcpy(y[fast].data(), dy, y[fast].size() * 4, cudaMemcpyDeviceToHost);
    }
    double num = 0, den = 0;
    for (size_t i = 0; i < y[0].size(); ++i) { const double e = (double)y[1][i] - y[0][i]; num += e * e; den += (double)y[0][i] * y[0][i]; }
    const double rel = std::sqrt(num / den);
    const bool ok = cudaGetLastError() == cudaSuccess && (exact ? memcmp(y[0].data(), y[1].data(), y[0].size() * 4) == 0 : rel < 1e-5);
    pass = pass && ok;
    printf("%-16s %5dx%-5d T=%-4d old %7.3f ms  new %7.3f ms  %5.2fx  rel err %.1e%s\n", name, in, out, T, ms[0], ms[1], ms[0] / ms[1], rel, ok ? "" : "  FAIL");
    cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dq);
}

template <typename T>
static T *dev(const std::vector<T> &h) {
    T *p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
static std::vector<float> normal(size_t n, float sigma = 1.0f) {
    std::normal_distribution<float> nd(0.0f, sigma);
    std::vector<float> v(n);
    for (float &x : v) x = nd(rng);
    return v;
}
static std::vector<float> host(const float *d, size_t n) {
    std::vector<float> h(n);
    cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
    return h;
}
static void report(const char *name, const double (&ms)[2], const std::vector<float> &a, const std::vector<float> &b, double tol) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { const double e = (double)b[i] - a[i]; num += e * e; den += (double)a[i] * a[i]; }
    const double rel = std::sqrt(num / den);
    const bool ok = cudaGetLastError() == cudaSuccess && rel < tol;
    pass = pass && ok;
    printf("%-34s old %7.3f ms  new %7.3f ms  %5.2fx  rel err %.1e%s\n", name, ms[0], ms[1], ms[0] / ms[1], rel, ok ? "" : "  FAIL");
}

// 8 experts of one layer with uneven token counts, as one ring group of the layer-major prefill.
static void moe(const char *name, uint32_t gu_qt, uint32_t dn_qt, double tol) {
    constexpr int NE = 8, C = 1024;
    LayerExpDescGPU ld{};
    ld.gate_qtype = ld.up_qtype = gu_qt;
    ld.down_qtype = dn_qt;
    // Planar offsets as tools/q4pack.py lays them out.
    auto layout = [](uint32_t qt, size_t sb, uint32_t &hm, uint32_t &sc, uint32_t &d) -> size_t {
        size_t off = 0;
        auto put = [&](size_t per_sb) { const size_t o = off; off = q4_align_up(off + sb * per_sb); return (uint32_t)o; };
        switch (qt) {
            case QT_Q3_K:   put(64);  hm = put(32); sc = put(16); d = put(2); break;
            case QT_Q2_K:   put(64);  sc = put(16); d = put(4); break;
            case QT_IQ3_S:  put(64);  hm = put(8); put(32); sc = put(8); d = put(2); break;
            case QT_IQ4_XS: put(128); sc = put(8); d = put(2); break;
            default: put(qt == QT_Q5_K ? 176 : 144); break;
        }
        return off;
    };
    const size_t gu_sb = 2 * Q4_INTER * (Q4_N_EMBD / 256), dn_sb = Q4_N_EMBD * (Q4_INTER / 256);
    const size_t gu_bytes = layout(gu_qt, gu_sb, ld.gu_hm_off, ld.gu_sc_off, ld.gu_d_off);
    const size_t dn_bytes = layout(dn_qt, dn_sb, ld.dn_hm_off, ld.dn_sc_off, ld.dn_d_off);
    std::vector<uint8_t> w(NE * (gu_bytes + dn_bytes));
    for (auto &b : w) b = (uint8_t)rng();
    auto scales = [&](size_t base, uint32_t qt, size_t sb, uint32_t d_off) {
        const size_t step = qt == QT_Q5_K ? 176 : qt == QT_Q4_K ? 144 : qt == QT_Q2_K ? 4 : 2;
        const int n = (qt == QT_Q5_K || qt == QT_Q4_K || qt == QT_Q2_K) ? 2 : 1;
        for (size_t i = 0; i < sb; ++i) for (int k = 0; k < n; ++k) {
            const uint16_t h = 0x1000 | (rng() & 0x0bff);
            memcpy(&w[base + d_off + i * step + k * 2], &h, 2);
        }
    };
    for (int e = 0; e < NE; ++e) {
        scales(e * (gu_bytes + dn_bytes), gu_qt, gu_sb, ld.gu_d_off);
        scales(e * (gu_bytes + dn_bytes) + gu_bytes, dn_qt, dn_sb, ld.dn_d_off);
    }
    uint8_t *dw = dev(w);
    std::vector<const uint8_t *> gu, dn;
    std::vector<int> tok;
    std::vector<float> pw;
    std::vector<int> cnt = {512, 300, 33, 1, 150, 8, 97, 64}, off;
    for (int e = 0; e < NE; ++e) {
        gu.push_back(dw + e * (gu_bytes + dn_bytes));
        dn.push_back(gu.back() + gu_bytes);
        off.push_back((int)tok.size());
        for (int i = 0; i < cnt[e]; ++i) { tok.push_back((i * 2 + e) % C); pw.push_back(0.1f + (rng() % 100) * 0.01f); }
    }
    const int np = (int)tok.size();
    float *x = dev(normal((size_t)C * Q4_N_EMBD)), *out = dev(std::vector<float>((size_t)C * Q4_N_EMBD));
    float *act = dev(std::vector<float>((size_t)np * Q4_INTER));
    MoeQ81Block *xq = dev(std::vector<MoeQ81Block>((size_t)C * 64)), *aq = dev(std::vector<MoeQ81Block>((size_t)np * 16));
    moe_launch_quant_q8_1(x, xq, Q4_N_EMBD, C, S);
    auto dgu = dev(gu), ddn = dev(dn);
    int *dtok = dev(tok); float *dpw = dev(pw);
    double ms[2];
    std::vector<float> y[2], a[2];
    for (int fast = 0; fast < 2; ++fast) {
        setenv(runtime::kEnvPfMoeBigtile, fast ? "1" : "0", 1);
        const int tile = moe_prefill_tile(ld);
        std::vector<int> ex, to, tn;
        for (int e = 0; e < NE; ++e) for (int p = 0; p < cnt[e]; p += tile) {
            ex.push_back(e); to.push_back(off[e] + p); tn.push_back(std::min(tile, cnt[e] - p));
        }
        int *dex = dev(ex), *dto = dev(to), *dtn = dev(tn);
        ms[fast] = best_ms([&] {
            cudaMemsetAsync(out, 0, (size_t)C * Q4_N_EMBD * 4, S);
            moe_launch_prefill_hits(ld, dgu, ddn, dex, dto, dtn, dtok, dpw, xq, x, act, aq, out, NE, (int)ex.size(), np, C, tile, S);
        });
        y[fast] = host(out, (size_t)C * Q4_N_EMBD);
        a[fast] = host(act, (size_t)np * Q4_INTER);
        cudaFree(dex); cudaFree(dto); cudaFree(dtn);
    }
    report((std::string("MoE ") + name + " act").c_str(), ms, a[0], a[1], std::max(1e-6, tol > 1e-3 ? tol : 0));
    report((std::string("MoE ") + name + " out").c_str(), ms, y[0], y[1], tol);
    for (void *p : {(void *)dw, (void *)x, (void *)out, (void *)act, (void *)xq, (void *)aq, (void *)dgu, (void *)ddn, (void *)dtok, (void *)dpw}) cudaFree(p);
}

static void qsa(const char *name, KvMode mode, int pos0, int T) {
    const int ctx = 8192, n = pos0 + T;
    const size_t w = Q4_N_HEADS * Q4_HEAD_DIM;
    std::vector<uint8_t> kz(q4_k_row_bytes(mode) * ctx), vz(q4_v_row_bytes(mode) * ctx);
    uint8_t *k = dev(kz), *v = dev(vz);
    float *qf = dev(normal(512 * 2 * w)), *kc = dev(normal(512 * (size_t)Q4_KV_DIM)), *vc = dev(normal(512 * (size_t)Q4_KV_DIM));
    float *ones = dev(std::vector<float>(Q4_N_EMBD, 1.0f)), *cur = dev(normal((size_t)512 * Q4_N_EMBD));
    float *q = dev(std::vector<float>(512 * w)), *g = dev(std::vector<float>(512 * w)), *out = dev(std::vector<float>(512 * w));
    DevTensor iq{}, ik{};
    float *wq = dev(normal((size_t)Q4_N_EMBD * Q4_IDX_HEADS * Q4_IDX_DIM, 0.02f)), *wk = dev(normal((size_t)Q4_N_EMBD * Q4_IDX_DIM, 0.02f));
    iq.dev = wq; iq.qtype = QT_F32; iq.in_dim = Q4_N_EMBD; iq.out_dim = Q4_IDX_HEADS * Q4_IDX_DIM;
    ik.dev = wk; ik.qtype = QT_F32; ik.in_dim = Q4_N_EMBD; ik.out_dim = Q4_IDX_DIM;
    float *pooled = dev(normal((size_t)ctx / 4 * Q4_IDX_DIM)), *tail = dev(std::vector<float>((size_t)Q4_IDX_TAIL_RING * Q4_IDX_DIM));
    float *ixq = dev(std::vector<float>((size_t)512 * Q4_IDX_HEADS * Q4_IDX_DIM)), *ixs = dev(std::vector<float>((size_t)512 * ctx / 4));
    int *ids = dev(std::vector<int>((size_t)512 * Q4_QSA_ID_STRIDE));
    for (int p = 0; p < n; p += 512) {
        attn_prep_rope_kv(qf, kc, vc, ones, ones, q, g, k, v, mode, p, std::min(512, n - p), 3, S);
    }
    attn_prep_rope_kv(qf, kc, vc, ones, ones, q, g, k, v, mode, pos0, T, 3, S);
    double ms[2];
    std::vector<float> y[2];
    for (int fast = 0; fast < 2; ++fast) {
        setenv(runtime::kEnvPfQsaFast, fast ? "1" : "0", 1);
        ms[fast] = best_ms([&] {
            qsa_indexer_and_attn(0, cur, iq, ik, ones, ones, pooled, tail, ixq, ixs, ids, k, v, mode, q, g, out, pos0, T, ctx, 3, S);
        });
        y[fast] = host(out, T * w);
    }
    report((std::string("QSA ") + name + " pos=" + std::to_string(pos0) + " T=" + std::to_string(T)).c_str(), ms, y[0], y[1], 1e-5);
    for (void *p : {(void *)k, (void *)v, (void *)qf, (void *)kc, (void *)vc, (void *)ones, (void *)cur, (void *)q, (void *)g, (void *)out,
                    (void *)wq, (void *)wk, (void *)pooled, (void *)tail, (void *)ixq, (void *)ixs, (void *)ids}) cudaFree(p);
}

static void gdn(int T, const char *flag) {
    const size_t ns = (size_t)Q4_SSM_NV * Q4_SSM_HD * Q4_SSM_HD;
    float *qkvz = dev(normal((size_t)T * (Q4_SSM_CONV_CH + Q4_SSM_Z_DIM))), *ba = dev(normal((size_t)T * 2 * Q4_SSM_NV));
    float *cw = dev(normal((size_t)Q4_SSM_CONV_CH * Q4_SSM_CONV_K, 0.5f));
    std::vector<float> ha(Q4_SSM_NV), hs = normal(ns, 0.1f);
    for (int i = 0; i < Q4_SSM_NV; ++i) ha[i] = i == 0 ? -200.0f : -0.01f * (i + 1); // head 0: decay underflows to 0
    float *a = dev(ha), *dt = dev(normal(Q4_SSM_NV)), *nw = dev(normal(Q4_SSM_HD));
    float *cs = dev(std::vector<float>((size_t)Q4_SSM_CONV_CH * 3)), *st = dev(hs), *st0 = dev(hs);
    float *conv = dev(std::vector<float>((size_t)T * Q4_SSM_CONV_CH)), *out = dev(std::vector<float>((size_t)T * Q4_SSM_Z_DIM));
    double ms[2];
    std::vector<float> y[2], s[2];
    for (int fast = 0; fast < 2; ++fast) {
        setenv(flag, fast ? "1" : "0", 1);
        ms[fast] = best_ms([&] {
            cudaMemcpyAsync(st, st0, ns * 4, cudaMemcpyDeviceToDevice, S);
            cudaMemsetAsync(cs, 0, (size_t)Q4_SSM_CONV_CH * 12, S);
            gdn_prefill_forward(0, qkvz, ba, cw, a, dt, nw, cs, st, conv, out, T, S);
        });
        y[fast] = host(out, (size_t)T * Q4_SSM_Z_DIM);
        s[fast] = host(st, ns);
    }
    report((std::string(flag) + " out T=" + std::to_string(T)).c_str(), ms, y[0], y[1], 1e-4);
    report((std::string(flag) + " state T=" + std::to_string(T)).c_str(), ms, s[0], s[1], 1e-4);
    for (float *p : {qkvz, ba, cw, a, dt, nw, cs, st, st0, conv, out}) cudaFree(p);
}

// Indexer block scorer alone, on a simulated context: rows must match bit for bit, also where a row is left unwritten.
static void qsa_scores(int n_kv, int T, bool devpos) {
    const int nb = (n_kv + 3) / 4, pos0 = n_kv - T;
    float *pooled = dev(normal((size_t)nb * Q4_IDX_DIM)), *q = dev(normal((size_t)T * Q4_IDX_HEADS * Q4_IDX_DIM));
    float *sc = dev(std::vector<float>((size_t)T * nb));
    int *dp = dev(std::vector<int>{pos0});
    double ms[2];
    std::vector<float> y[2];
    for (int fast = 0; fast < 2; ++fast) {
        setenv(runtime::kEnvQsaRows, fast ? "1" : "0", 1);
        cudaMemset(sc, 0xff, (size_t)T * nb * 4);
        ms[fast] = best_ms([&] { qsa_block_scores(pooled, q, devpos ? 0 : pos0, devpos ? dp : nullptr, T, nb, nb, sc, S); });
        y[fast] = host(sc, (size_t)T * nb);
    }
    const bool ok = cudaGetLastError() == cudaSuccess && memcmp(y[0].data(), y[1].data(), y[0].size() * 4) == 0;
    pass = pass && ok;
    printf("QSA scores n_kv=%-6d T=%-3d %-8s old %7.3f ms  new %7.3f ms  %5.2fx  %s\n", n_kv, T, devpos ? "devpos" : "", ms[0], ms[1], ms[0] / ms[1],
           ok ? "bit-exact" : "FAIL");
    cudaFree(pooled); cudaFree(q); cudaFree(sc); cudaFree(dp);
}

int main() {
    if (cudaStreamCreate(&S) != cudaSuccess) return 1;
    for (int T : {512, 45, 9}) {
        dense("Q8_0 qkv_gate", QT_Q8_0, 2048, 12288, T, true);
        dense("Q8_0 attn_q", QT_Q8_0, 2048, 8192, T, true);
        dense("Q8_0 out", QT_Q8_0, 4096, 2048, T, true);
        dense("Q8_0 hc_down", QT_Q8_0, 8192, 260, T, true);
        dense("Q8_0 hc_up", QT_Q8_0, 256, 8192, T, true);
        dense("Q8_0 shexp gu", QT_Q8_0, 2048, 512, T, true);
        dense("Q8_0 shexp down", QT_Q8_0, 512, 2048, T, true);
        dense("Q8_0 beta_alpha", QT_Q8_0, 2048, 64, T, true);
        dense("F32 router", QT_F32, 2048, 256, T, false);
        dense("F32 shexp gate", QT_F32, 2048, 1, T, false);
        dense("BF16 ple_key", QT_BF16, 2048, 8192, T, false);
        dense("BF16 ix_q", QT_BF16, 2048, 512, T, false);
        dense("Q4_K eh_proj", QT_Q4_K, 4096, 2048, T, false);
        dense("Q4_K hc_down", QT_Q4_K, 8192, 260, T, false);
    }
    for (int T : {512, 65, 45, 9}) {
        const char *pipe = runtime::kEnvPfQ80Pipe;
        dense("pipe qkv_gate", QT_Q8_0, 2048, 12288, T, true, pipe);
        dense("pipe attn_q", QT_Q8_0, 2048, 8192, T, true, pipe);
        dense("pipe out", QT_Q8_0, 4096, 2048, T, true, pipe);
        dense("pipe hc_down", QT_Q8_0, 8192, 260, T, true, pipe);
        dense("pipe hc_up", QT_Q8_0, 256, 8192, T, true, pipe);
        dense("pipe shexp gu", QT_Q8_0, 2048, 512, T, true, pipe);
        dense("pipe shexp down", QT_Q8_0, 512, 2048, T, true, pipe);
        dense("pipe beta_alpha", QT_Q8_0, 2048, 64, T, true, pipe);
    }
    // Act differs by rounding only; that flips a few int8 steps when it is quantized for the down projection.
    moe("IQ3_S/Q4_K", QT_IQ3_S, QT_Q4_K, 3e-4);
    moe("IQ4_XS/Q4_K", QT_IQ4_XS, QT_Q4_K, 3e-4);
    moe("Q3_K/Q3_K", QT_Q3_K, QT_Q3_K, 3e-4);
    moe("Q2_K/Q2_K", QT_Q2_K, QT_Q2_K, 3e-4);
    // The old Q4_K/Q5_K gate/up kernels read FP32 activations, the new ones int8: quantization error is expected.
    moe("Q4_K/Q3_K", QT_Q4_K, QT_Q3_K, 3e-2);
    moe("Q5_K/Q2_K", QT_Q5_K, QT_Q2_K, 3e-2);
    for (KvMode m : {KV_INT8, KV_K8V4}) {
        qsa(m == KV_INT8 ? "int8" : "k8v4", m, 0, 512);
        qsa(m == KV_INT8 ? "int8" : "k8v4", m, 1900, 300);
        qsa(m == KV_INT8 ? "int8" : "k8v4", m, 4000, 512);
    }
    for (int T : {512, 256, 45, 17, 3}) { gdn(T, runtime::kEnvPfGdnFast); gdn(T, runtime::kEnvPfGdnChunk); }
    for (int n_kv : {2054, 4096, 32768, 131072}) {
        for (int T : {2, 3, 4, 5, 8, 12}) qsa_scores(n_kv, T, true);
        qsa_scores(n_kv, 300, false);
        qsa_scores(n_kv, 512, false);
    }
    printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
