// Correctness, determinism, accuracy and timing of src/dory2_gemv against the kernels in kernels_sm86_dense.
//   dory2_gemv_bench [check|acc|time] [q4.d2p q8.d2p]
#include "dory2_format.h"
#include "dory2_gemv.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace leanlab;

#define CK(e) do { cudaError_t ce_ = (e); if (ce_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(ce_)); exit(1); } } while (0)

static int g_fail = 0;
static cudaStream_t S;

struct Dev {
    void *p = nullptr;
    size_t n = 0;
    Dev(size_t bytes) : n(bytes) { CK(cudaMalloc(&p, bytes)); }
    ~Dev() { cudaFree(p); }
    float *f() { return static_cast<float *>(p); }
};

static size_t row_bytes(uint32_t q, int in) { return q4_ggml_row_bytes(q, in); }

// ---------------- CPU reference: exact decoded weights ----------------
static float half_f(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? std::ldexp(float(1024 + m), e - 25) : std::ldexp(float(m), -24);
    return (h & 0x8000) ? -v : v;
}

static void decode_row(uint32_t qt, const uint8_t *row, int in, float *y) {
    if (qt == QT_Q8_0) {
        for (int b = 0; b < in / 32; ++b, row += 34)
            for (int i = 0; i < 32; ++i) y[b * 32 + i] = half_f(row) * float(int8_t(row[2 + i]));
        return;
    }
    for (int b = 0; b < in / 256; ++b, y += 256) {
        if (qt == QT_Q6_K) {
            const uint8_t *B = row + size_t(b) * 210;
            const float d = half_f(B + 208);
            for (int n = 0; n < 256; n += 128) {
                const uint8_t *ql = B + n / 2, *qh = B + 128 + n / 4;
                const int8_t *sc = reinterpret_cast<const int8_t *>(B + 192) + n / 16;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q[4] = {(ql[l] & 15) | ((qh[l] & 3) << 4), (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4),
                                      (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4), (ql[l + 32] >> 4) | ((qh[l] >> 6) << 4)};
                    for (int g = 0; g < 4; ++g) y[n + 32 * g + l] = d * sc[is + 2 * g] * (q[g] - 32);
                }
            }
        } else {
            const uint8_t *B = row + size_t(b) * (qt == QT_Q4_K ? 144 : 176);
            const float d = half_f(B), mn = half_f(B + 2);
            const uint8_t *s = B + 4, *qh = B + 16, *ql = B + (qt == QT_Q4_K ? 16 : 48);
            for (int k = 0; k < 8; ++k) {
                const int sc = k < 4 ? s[k] & 63 : (s[k + 4] & 15) | ((s[k - 4] >> 6) << 4);
                const int m = k < 4 ? s[k + 4] & 63 : (s[k + 4] >> 4) | ((s[k] >> 6) << 4);
                for (int l = 0; l < 32; ++l) {
                    const uint8_t byte = ql[32 * (k / 2) + l];
                    int q = (k & 1) ? byte >> 4 : byte & 15;
                    if (qt == QT_Q5_K) q += ((qh[l] >> k) & 1) * 16;
                    y[32 * k + l] = d * sc * q - mn * m;
                }
            }
        }
    }
}

// x with per-block int8 quantization of block size bs (0: none)
static std::vector<float> fake_quant(const float *x, int n, int bs) {
    std::vector<float> o(x, x + n);
    for (int b = 0; bs && b < n; b += bs) {
        float a = 0;
        for (int i = b; i < b + bs; ++i) a = std::max(a, std::fabs(x[i]));
        for (int i = b; i < b + bs; ++i) o[i] = a > 0 ? std::nearbyint(x[i] * (127.0f / a)) * (a / 127.0f) : 0.0f;
    }
    return o;
}

// ---------------- data ----------------
enum Dist { GAUSS, RELU_SQ, OUTLIER };
static const char *DIST[] = {"gauss", "relu^2", "outlier"};

static std::vector<float> make_x(Dist d, size_t n, unsigned seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> N(0, 1);
    std::vector<float> x(n);
    for (float &v : x) {
        v = N(g);
        if (d == RELU_SQ) v = v > 0 ? v * v : 0.0f;
        if (d == OUTLIER && g() % 500 == 0) v *= 200.0f;
    }
    return x;
}

// random but valid blocks
static std::vector<uint8_t> synth(uint32_t qt, int in, int out, unsigned seed) {
    std::mt19937 g(seed);
    std::vector<uint8_t> w(row_bytes(qt, in) * out);
    for (uint8_t &b : w) b = g() & 255;
    const size_t blk = row_bytes(qt, 256);
    for (size_t at = 0; at < w.size(); at += blk) {
        const uint16_t d = 0x1400 + (g() % 0x800), dmin = 0x2000 + (g() % 0x800); // ~1e-3, ~1e-2
        if (qt == QT_Q6_K) memcpy(&w[at + 208], &d, 2);
        else { memcpy(&w[at], &d, 2); memcpy(&w[at + 2], &dmin, 2); }
    }
    return w;
}

// ---------------- bundle ----------------
struct Bundle {
    FILE *f = nullptr;
    Dory2Header h{};
    std::vector<TensorDesc> td;
    bool open(const char *path) {
        f = fopen(path, "rb");
        if (!f || fread(&h, sizeof(h), 1, f) != 1 || h.magic != D2P_MAGIC) return false;
        td.resize(h.n_tensors);
        return fread(td.data(), sizeof(TensorDesc), td.size(), f) == td.size();
    }
    std::vector<uint8_t> read(const TensorDesc &t) {
        std::vector<uint8_t> v(t.size_bytes);
        fseeko(f, h.data_offset + t.offset, SEEK_SET);
        if (fread(v.data(), 1, v.size(), f) != v.size()) { fprintf(stderr, "short read\n"); exit(1); }
        return v;
    }
    const TensorDesc *find(const std::string &n) {
        for (auto &t : td) if (n == t.name) return &t;
        fprintf(stderr, "no tensor %s\n", n.c_str());
        exit(1);
    }
};

// ---------------- runners ----------------
// y [T, out] from the new kernel, with a canary behind y and behind the workspace
static std::vector<float> run_new(const DevTensor &W, const std::vector<float> &x, int T) {
    const size_t ny = size_t(T) * W.out_dim, wsb = dory2_gemv_ws_bytes(W.in_dim, T);
    Dev dx(x.size() * 4), ws(wsb + 64), dy((ny + 64) * 4);
    CK(cudaMemcpy(dx.p, x.data(), size_t(T) * W.in_dim * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dy.p, 0xAB, dy.n));
    CK(cudaMemset(ws.p, 0xAB, ws.n));
    dory2_gemv_quant(dx.f(), ws.p, W.in_dim, T, S);
    if (!dory2_gemv(W, ws.p, dy.f(), T, S)) { fprintf(stderr, "dory2_gemv refused\n"); exit(1); }
    CK(cudaStreamSynchronize(S));
    std::vector<float> y(ny + 64);
    std::vector<uint8_t> tail(64);
    CK(cudaMemcpy(y.data(), dy.p, dy.n, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(tail.data(), static_cast<uint8_t *>(ws.p) + wsb, 64, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 64; ++i) {
        uint32_t u;
        memcpy(&u, &y[ny + i], 4);
        if (u != 0xABABABABu || tail[i] != 0xAB) { printf("FAIL canary T=%d\n", T); ++g_fail; break; }
    }
    y.resize(ny);
    return y;
}

static std::vector<float> run_old(const DevTensor &W, const std::vector<float> &x, int T) {
    Dev dx(x.size() * 4), q8(size_t(T) * (W.in_dim / 32) * sizeof(DenseQ81Block)), dy(size_t(T) * W.out_dim * 4);
    CK(cudaMemcpy(dx.p, x.data(), size_t(T) * W.in_dim * 4, cudaMemcpyHostToDevice));
    dense_quant_q8_1(dx.f(), static_cast<DenseQ81Block *>(q8.p), W.in_dim, T, S);
    dense_gemv_prefill(W, dx.f(), static_cast<DenseQ81Block *>(q8.p), dy.f(), T, S);
    CK(cudaStreamSynchronize(S));
    std::vector<float> y(size_t(T) * W.out_dim);
    CK(cudaMemcpy(y.data(), dy.p, dy.n, cudaMemcpyDeviceToHost));
    return y;
}

// y[tok] from T=1 calls
static std::vector<float> run_single(const DevTensor &W, const std::vector<float> &x, int T) {
    std::vector<float> y;
    for (int t = 0; t < T; ++t) {
        std::vector<float> xt(x.begin() + size_t(t) * W.in_dim, x.begin() + size_t(t + 1) * W.in_dim);
        auto yt = run_new(W, xt, 1);
        y.insert(y.end(), yt.begin(), yt.end());
    }
    return y;
}

static bool same(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * 4);
}

// ---------------- checks ----------------
static const uint32_t FMT[] = {QT_Q4_K, QT_Q5_K, QT_Q6_K};
static const char *qname(uint32_t q) {
    return q == QT_Q4_K ? "Q4_K" : q == QT_Q5_K ? "Q5_K" : q == QT_Q6_K ? "Q6_K" : q == QT_Q8_0 ? "Q8_0" : q == QT_BF16 ? "BF16" : "?";
}

static void check() {
    // every T 1..512 against T=1 calls, bit for bit; 77 rows exercises partial tiles; in=1280 has 5 blocks (not 4n)
    for (uint32_t qt : FMT)
        for (int in : {256, 1280}) {
            const int out = 77;
            auto w = synth(qt, in, out, 7 + qt);
            Dev dw(w.size());
            CK(cudaMemcpy(dw.p, w.data(), w.size(), cudaMemcpyHostToDevice));
            DevTensor W{dw.p, qt, in, out};
            auto x = make_x(OUTLIER, size_t(512) * in, 3);
            const auto ref = run_single(W, x, 512);
            // T=1 itself against the exact CPU product with 32-block int8 activations
            std::vector<float> row(in);
            double num = 0, den = 0;
            for (int r = 0; r < out; ++r) {
                decode_row(qt, w.data() + r * row_bytes(qt, in), in, row.data());
                for (int t = 0; t < 8; ++t) {
                    auto xq = fake_quant(&x[size_t(t) * in], in, 32);
                    double e = 0;
                    for (int i = 0; i < in; ++i) e += double(row[i]) * xq[i];
                    num += std::pow(ref[size_t(t) * out + r] - e, 2);
                    den += e * e;
                }
            }
            const double err = std::sqrt(num / den);
            int bad = 0;
            for (int T = 1; T <= 512; ++T) {
                std::vector<float> xt(x.begin(), x.begin() + size_t(T) * in), e(ref.begin(), ref.begin() + size_t(T) * out);
                if (!same(run_new(W, xt, T), e)) { if (!bad) printf("  first mismatch T=%d\n", T); ++bad; }
            }
            printf("%s in=%d out=%d: T=1 vs CPU int8-32 rel %.2e; T=1..512 vs T=1 calls: %d mismatches\n", qname(qt), in, out, err, bad);
            if (bad || !(err < 1e-5)) ++g_fail;
        }
    // graph capture
    {
        const int in = 3072, out = 512, T = 20;
        auto w = synth(QT_Q4_K, in, out, 1);
        auto x = make_x(GAUSS, size_t(T) * in, 2);
        Dev dw(w.size()), dx(x.size() * 4), ws(dory2_gemv_ws_bytes(in, T)), dy(size_t(T) * out * 4);
        CK(cudaMemcpy(dw.p, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx.p, x.data(), dx.n, cudaMemcpyHostToDevice));
        DevTensor W{dw.p, QT_Q4_K, in, out};
        const auto e = run_new(W, x, T);
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(S, cudaStreamCaptureModeGlobal));
        dory2_gemv_quant(dx.f(), ws.p, W.in_dim, T, S);
        dory2_gemv(W, ws.p, dy.f(), T, S);
        CK(cudaStreamEndCapture(S, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CK(cudaGraphLaunch(ge, S));
        std::vector<float> y(e.size());
        CK(cudaMemcpy(y.data(), dy.p, dy.n, cudaMemcpyDeviceToHost));
        printf("graph capture: %s\n", same(y, e) ? "identical" : "FAIL");
        if (!same(y, e)) ++g_fail;
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    }
}

// ---------------- accuracy ----------------
struct Case { const char *name; uint32_t qt; int in, out; std::vector<uint8_t> w; };

static std::vector<Case> real_cases(Bundle &q4) {
    std::vector<Case> c;
    for (const char *n : {"model.layers.1.mixer.up_proj.weight", "model.layers.1.mixer.down_proj.weight",
                          "model.layers.14.mixer.v_proj.weight", "model.layers.14.mixer.out_proj.weight",
                          "model.layers.5.mixer.k_proj.weight", "lm_head.weight"}) {
        const TensorDesc *t = q4.find(n);
        c.push_back({n, t->qtype, int(t->dims[0]), int(t->dims[1]), q4.read(*t)});
    }
    c.push_back({"synthetic Q5_K", QT_Q5_K, 3072, 3072, synth(QT_Q5_K, 3072, 3072, 11)});
    return c;
}

// q4w: what Q4/Q6 weights themselves cost, ||(W - W_q8) x|| / ||W_q8 x||
static void accuracy(Bundle &q4, Bundle &q8) {
    printf("\nrel L2 error vs decoded weights x FP32 activations (64 rows x 4 tokens); c32/c256 = CPU int8 blocks of 32/256\n");
    printf("%-42s %-5s %-8s %9s %9s %9s %9s\n", "tensor", "type", "x", "new", "old", "c32", "c256");
    printf("(q4w: error of the quantized weights themselves against the Q8_0 bundle)\n");
    for (auto &c : real_cases(q4)) {
        const int T = 4, R = 64;
        Dev dw(c.w.size());
        CK(cudaMemcpy(dw.p, c.w.data(), c.w.size(), cudaMemcpyHostToDevice));
        DevTensor W{dw.p, c.qt, c.in, c.out};
        for (Dist d : {GAUSS, RELU_SQ, OUTLIER}) {
            auto x = make_x(d, size_t(T) * c.in, 5);
            const auto yn = run_new(W, x, T), yo = run_old(W, x, T);
            double num[4] = {}, den = 0, wnum = 0, wden = 0;
            std::vector<float> row(c.in), row8(c.in);
            std::vector<uint8_t> w8;
            if (!strstr(c.name, "synthetic")) w8 = q8.read(*q8.find(c.name));
            std::vector<std::vector<float>> xq32, xq256;
            for (int t = 0; t < T; ++t) {
                xq32.push_back(fake_quant(&x[size_t(t) * c.in], c.in, 32));
                xq256.push_back(fake_quant(&x[size_t(t) * c.in], c.in, 256));
            }
            for (int i = 0; i < R; ++i) {
                const int r = int(size_t(i) * (c.out - 1) / (R - 1));
                decode_row(c.qt, c.w.data() + r * row_bytes(c.qt, c.in), c.in, row.data());
                if (!w8.empty()) decode_row(QT_Q8_0, w8.data() + r * row_bytes(QT_Q8_0, c.in), c.in, row8.data());
                for (int t = 0; t < T; ++t) {
                    double e = 0, a = 0, b = 0;
                    for (int j = 0; j < c.in; ++j) {
                        e += double(row[j]) * x[size_t(t) * c.in + j];
                        a += double(row[j]) * xq32[t][j];
                        b += double(row[j]) * xq256[t][j];
                    }
                    const double v[4] = {yn[size_t(t) * c.out + r], yo[size_t(t) * c.out + r], a, b};
                    for (int k = 0; k < 4; ++k) num[k] += (v[k] - e) * (v[k] - e);
                    den += e * e;
                    if (!w8.empty()) {
                        double h = 0;
                        for (int j = 0; j < c.in; ++j) h += double(row8[j]) * x[size_t(t) * c.in + j];
                        wnum += (e - h) * (e - h);
                        wden += h * h;
                    }
                }
            }
            printf("%-42s %-5s %-8s %9.2e %9.2e %9.2e %9.2e q4w %9.2e\n", c.name, qname(c.qt), DIST[d], std::sqrt(num[0] / den),
                   std::sqrt(num[1] / den), std::sqrt(num[2] / den), std::sqrt(num[3] / den), wden > 0 ? std::sqrt(wnum / wden) : 0.0);
        }
        // determinism, and batched == single, on the real tensor
        auto x = make_x(OUTLIER, size_t(64) * c.in, 9);
        const auto one = run_single(W, x, 16);
        for (int Tn : {4, 16, 64}) {
            std::vector<float> xt(x.begin(), x.begin() + size_t(Tn) * c.in);
            const auto a = run_new(W, xt, Tn), b = run_new(W, xt, Tn);
            const bool det = same(a, b), id = !memcmp(a.data(), one.data(), std::min(a.size(), one.size()) * 4);
            if (!det || !id) { printf("  FAIL T=%d deterministic=%d equals_T1=%d\n", Tn, det, id); ++g_fail; }
        }
    }
}

// ---------------- timing ----------------
static double time_ms(cudaEvent_t a, cudaEvent_t b, int reps) {
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms / reps;
}

template <class Fn>
static double best_ms(Fn fn) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, S));
    fn();
    CK(cudaEventRecord(b, S));
    CK(cudaStreamSynchronize(S));
    const int reps = std::max(1, std::min(64, int(8.0 / std::max(0.01, time_ms(a, b, 1))))); // ~8 ms per sample
    double best = 1e30;
    for (int s = 0; s < 7; ++s) {
        CK(cudaEventRecord(a, S));
        for (int i = 0; i < reps; ++i) fn();
        CK(cudaEventRecord(b, S));
        CK(cudaStreamSynchronize(S));
        best = std::min(best, time_ms(a, b, reps));
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best;
}

static const int TS[] = {1, 4, 16, 64, 512};
constexpr int NT = 5;

struct Shape { int in, out; uint32_t qt; int n1 = 0, nrec = 0; const TensorDesc *t = nullptr; double old_ms[NT] = {}, new_ms[NT] = {}; };

static void timing(Bundle &b, const char *label) {
    const char *only = getenv("ONLY"); // substring of the row label
    std::map<std::string, Shape> m;
    for (auto &t : b.td) {
        const std::string n = t.name;
        if (t.ndims != 2 || n.find("embed") != n.npos || n.find("conv1d") != n.npos || n.find("conditioner") != n.npos ||
            n.find("_head.weight") != n.npos && n != "lm_head.weight" || n.find("adapter_gate") != n.npos || n.find("loop_seam") != n.npos)
            continue;
        char key[64];
        snprintf(key, sizeof(key), "%s %6u x %6u %s", qname(t.qtype), t.dims[1], t.dims[0], n == "lm_head.weight" ? "lm" : "");
        Shape &s = m[key];
        s.in = t.dims[0]; s.out = t.dims[1]; s.qt = t.qtype; s.t = &t;
        int layer = -1;
        sscanf(n.c_str(), "model.layers.%d.", &layer);
        const bool rec = (layer >= D2_N_INPUT && layer < D2_N_INPUT + D2_N_RECURRENT) || n.find("state_update") != n.npos;
        ++(rec ? s.nrec : s.n1);
    }
    printf("\n%s: ms per matrix (best of 7), old = dense_gemv_prefill, new = dory2_gemv (Q4/Q5/Q6 only)\n", label);
    printf("%-28s %5s %5s | %4s %9s %9s %7s %7s\n", "type out x in", "n1", "nrec", "T", "old ms", "new ms", "old GB/s", "new GB/s");
    for (auto &[key, s] : m) {
        if (only && key.find(only) == key.npos) continue;
        auto w = b.read(*s.t);
        Dev dw(w.size());
        CK(cudaMemcpy(dw.p, w.data(), w.size(), cudaMemcpyHostToDevice));
        DevTensor W{dw.p, s.qt, s.in, s.out};
        for (int i = 0; i < NT; ++i) {
            const int T = TS[i];
            if (s.out > D2_INTER && T > 64) { s.old_ms[i] = s.new_ms[i] = s.old_ms[i - 1] * T / TS[i - 1]; continue; }
            auto x = make_x(GAUSS, size_t(T) * s.in, 4);
            Dev dx(x.size() * 4), q8(size_t(T) * (s.in / 32) * sizeof(DenseQ81Block)), ws(dory2_gemv_ws_bytes(s.in, T)),
                dy(size_t(T) * s.out * 4);
            CK(cudaMemcpy(dx.p, x.data(), dx.n, cudaMemcpyHostToDevice));
            auto *q = static_cast<DenseQ81Block *>(q8.p);
            s.old_ms[i] = best_ms([&] {
                dense_quant_q8_1(dx.f(), q, s.in, T, S);
                dense_gemv_prefill(W, dx.f(), q, dy.f(), T, S);
            });
            const bool mine = s.qt == QT_Q4_K || s.qt == QT_Q5_K || s.qt == QT_Q6_K;
            s.new_ms[i] = mine ? best_ms([&] { dory2_gemv_quant(dx.f(), ws.p, s.in, T, S); dory2_gemv(W, ws.p, dy.f(), T, S); }) : s.old_ms[i];
            const double gb = double(w.size()) / 1e6;
            printf("%-28s %5d %5d | %4d %9.4f %9.4f %7.1f %7.1f\n", key.c_str(), s.n1, s.nrec, T, s.old_ms[i], s.new_ms[i],
                   gb / s.old_ms[i], gb / s.new_ms[i]);
        }
        fflush(stdout);
        if (system("nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv,noheader")) {}
    }
    printf("\n%s: summed matrix time only; recurrent matrices counted K times, lm_head once per token (once per chunk for T>1)\n", label);
    for (int K : {1, 4})
        for (int i = 0; i < NT; ++i) {
            double o = 0, n = 0;
            for (auto &[key, s] : m) {
                const bool lm = s.out > D2_INTER;
                const double cnt = s.n1 + double(K) * s.nrec;
                o += cnt * (lm ? s.old_ms[0] : s.old_ms[i]);
                n += cnt * (lm ? s.new_ms[0] : s.new_ms[i]);
            }
            printf("K=%d T=%3d: old %8.2f ms/step %7.1f tok/s | new %8.2f ms/step %7.1f tok/s\n", K, TS[i], o, TS[i] * 1e3 / o, n, TS[i] * 1e3 / n);
        }
}

int main(int argc, char **argv) {
    const std::string mode = argc > 1 ? argv[1] : "check";
    const char *p4 = argc > 2 ? argv[2] : "/run/media/nii/pohjola/models/nvidia/dory2_4b_q4.d2p";
    const char *p8 = argc > 3 ? argv[3] : "/run/media/nii/pohjola/models/nvidia/dory2_4b_q8.d2p";
    CK(cudaStreamCreate(&S));
    Bundle q4, q8;
    if (mode != "check" && (!q4.open(p4) || !q8.open(p8))) { fprintf(stderr, "cannot open bundles\n"); return 1; }
    if (mode == "check") check();
    else if (mode == "acc") accuracy(q4, q8);
    else if (mode == "time4") timing(q4, "q4");
    else if (mode == "time8") timing(q8, "q8");
    printf("%s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail != 0;
}
