// tuff-dory2: greedy decode from token ids (no tokenizer yet), parity dumps, GDP / WHT / KV quantizer self-tests.
#include "dory2_cartridge.hpp"
#include "dory2_engine.hpp"
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace leanlab;

namespace {

constexpr int H = D2_HIDDEN;

#define CUDA_OK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------------------
// --selftest: d2_gdp_mixer against a direct CPU version of the reference (dory2_torch.py).
// ---------------------------------------------------------------------------
struct CpuGdp {
    const std::vector<float> &w, &A_log, &dt_bias;
    std::vector<float> hist = std::vector<float>(3 * D2_CONV_DIM, 0.0f);
    std::vector<float> S = std::vector<float>(D2_GDP_HV * D2_GDP_DK * D2_GDP_DV, 0.0f);

    void token(const float *mixed, const float *a, const float *b, float *out) {
        std::vector<float> c(D2_CONV_DIM);
        for (int i = 0; i < D2_CONV_DIM; ++i) {
            float *h = &hist[0];
            const float h0 = h[i], h1 = h[D2_CONV_DIM + i], h2 = h[2 * D2_CONV_DIM + i], x = mixed[i];
            const float y = w[i * 4 + 3] * x + w[i * 4 + 2] * h2 + w[i * 4 + 1] * h1 + w[i * 4] * h0;
            c[i] = y / (1.0f + std::exp(-y));
            h[i] = h1; h[D2_CONV_DIM + i] = h2; h[2 * D2_CONV_DIM + i] = x;
        }
        auto normalize = [&](int off, float scale) {
            float n = 0.0f;
            for (int i = 0; i < D2_GDP_DK; ++i) n += c[off + i] * c[off + i];
            for (int i = 0; i < D2_GDP_DK; ++i) c[off + i] *= scale / std::sqrt(n + D2_L2_EPS);
        };
        for (int s = 0; s < D2_GDP_M * D2_GDP_HK; ++s) normalize(D2_CONV_V + s * D2_GDP_DK, 1.0f);
        for (int s = 0; s < D2_GDP_HK; ++s) normalize(D2_CONV_V + D2_CONV_KEY + s * D2_GDP_DK, 0.125f);
        for (int h = 0; h < D2_GDP_HV; ++h) {
            float *S_h = &S[h * D2_GDP_DK * D2_GDP_DV];
            const int kh = h / (D2_GDP_HV / D2_GDP_HK);
            const float decay = std::exp(-std::exp(A_log[h]) * std::log1p(std::exp(a[h] + dt_bias[h])));
            for (int i = 0; i < D2_GDP_DK * D2_GDP_DV; ++i) S_h[i] *= decay;
            for (int m = 0; m < D2_GDP_M; ++m) {
                const float *k = &c[D2_CONV_V + (m * D2_GDP_HK + kh) * D2_GDP_DK];
                const float *v = &c[(m * D2_GDP_HV + h) * D2_GDP_DV];
                const float beta = 1.0f / (1.0f + std::exp(-b[m * D2_GDP_HV + h]));
                float err[D2_GDP_DV];
                for (int j = 0; j < D2_GDP_DV; ++j) {
                    float pred = 0.0f;
                    for (int i = 0; i < D2_GDP_DK; ++i) pred += k[i] * S_h[i * D2_GDP_DV + j];
                    err[j] = (v[j] - pred) * beta;
                }
                for (int i = 0; i < D2_GDP_DK; ++i)
                    for (int j = 0; j < D2_GDP_DV; ++j) S_h[i * D2_GDP_DV + j] += k[i] * err[j];
            }
            const float *q = &c[D2_CONV_V + D2_CONV_KEY + kh * D2_GDP_DK];
            for (int j = 0; j < D2_GDP_DV; ++j) {
                float y = 0.0f;
                for (int i = 0; i < D2_GDP_DK; ++i) y += q[i] * S_h[i * D2_GDP_DV + j];
                out[h * D2_GDP_DV + j] = y;
            }
        }
    }
};

struct Dev {
    float *p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) { CUDA_OK(cudaMalloc(&p, n * 4)); CUDA_OK(cudaMemset(p, 0, n * 4)); }
    ~Dev() { cudaFree(p); }
    void put(const float *h, size_t count) { CUDA_OK(cudaMemcpy(p, h, count * 4, cudaMemcpyHostToDevice)); }
    std::vector<float> get(size_t count) const {
        std::vector<float> h(count);
        CUDA_OK(cudaMemcpy(h.data(), p, count * 4, cudaMemcpyDeviceToHost));
        return h;
    }
};

float rel_diff(const std::vector<float> &a, const std::vector<float> &b) {
    float d = 0.0f, m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        d = std::max(d, std::fabs(a[i] - b[i]));
        m = std::max(m, std::fabs(b[i]));
    }
    return d / (m > 0.0f ? m : 1.0f);
}

// The kernel keeps the conv history as [3][width] per v/k/q segment.
std::vector<float> packed(const std::vector<float> &h) {
    std::vector<float> out(h.size());
    const int width[3] = {D2_CONV_V, D2_CONV_KEY, D2_CONV_Q};
    for (int s = 0, off = 0; s < 3; off += width[s++])
        for (int lag = 0; lag < 3; ++lag)
            std::copy_n(&h[lag * D2_CONV_DIM + off], width[s], &out[3 * off + lag * width[s]]);
    return out;
}

int selftest() {
    std::mt19937 rng(1);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    auto random = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float &x : v) x = gauss(rng) * scale;
        return v;
    };
    const std::vector<float> w = random((size_t)D2_CONV_DIM * 4, 0.5f), A_log = random(D2_GDP_HV, 0.5f),
                             dt_bias = random(D2_GDP_HV, 1.0f);
    Dev dw(w.size()), dA(D2_GDP_HV), ddt(D2_GDP_HV);
    dw.put(w.data(), w.size());
    dA.put(A_log.data(), D2_GDP_HV);
    ddt.put(dt_bias.data(), D2_GDP_HV);
    bool ok = true;
    for (int T : {1, 7, 64}) {
        CpuGdp cpu{w, A_log, dt_bias};
        Dev hist(3 * D2_CONV_DIM), state((size_t)D2_GDP_HV * D2_GDP_DK * D2_GDP_DV), conv((size_t)T * D2_CONV_DIM),
            v((size_t)T * D2_CONV_V), k((size_t)T * D2_CONV_KEY), q((size_t)T * D2_CONV_Q),
            a((size_t)T * D2_GDP_HV), b((size_t)T * D2_GDP_M * D2_GDP_HV), out((size_t)T * H);
        for (int call = 0; call < 3; ++call) { // calls 2 and 3 start from the carried state
            const std::vector<float> mixed = random((size_t)T * D2_CONV_DIM, 1.0f), ha = random(a.n, 1.0f),
                                     hb = random(b.n, 1.0f);
            std::vector<float> ref((size_t)T * H), hv(v.n), hk(k.n), hq(q.n);
            for (int t = 0; t < T; ++t) {
                const float *m = &mixed[(size_t)t * D2_CONV_DIM];
                cpu.token(m, &ha[(size_t)t * D2_GDP_HV], &hb[(size_t)t * D2_GDP_M * D2_GDP_HV], &ref[(size_t)t * H]);
                std::copy(m, m + D2_CONV_V, &hv[(size_t)t * D2_CONV_V]);
                std::copy(m + D2_CONV_V, m + D2_CONV_V + D2_CONV_KEY, &hk[(size_t)t * D2_CONV_KEY]);
                std::copy(m + D2_CONV_V + D2_CONV_KEY, m + D2_CONV_DIM, &hq[(size_t)t * D2_CONV_Q]);
            }
            v.put(hv.data(), v.n); k.put(hk.data(), k.n); q.put(hq.data(), q.n);
            a.put(ha.data(), a.n); b.put(hb.data(), b.n);
            d2_gdp_mixer(v.p, k.p, q.p, dw.p, hist.p, conv.p, a.p, b.p, dA.p, ddt.p, state.p, out.p, T, nullptr);
            CUDA_OK(cudaGetLastError());
            const float d_out = rel_diff(out.get(out.n), ref), d_state = rel_diff(state.get(state.n), cpu.S),
                        d_hist = rel_diff(hist.get(hist.n), packed(cpu.hist));
            const bool pass = d_out < 1e-5f && d_state < 1e-5f && d_hist == 0.0f;
            printf("gdp T=%-2d call %d: max|diff|/max|ref| out %.2e state %.2e hist %.2e %s\n", T, call, d_out,
                   d_state, d_hist, pass ? "ok" : "FAIL");
            ok = ok && pass;
        }
    }
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// --selftest: signed WHT-128 and the KV quantizers against CPU versions.
// ---------------------------------------------------------------------------
constexpr int HD = D2_HEAD_DIM;

void cpu_wht(float *x) { // y = H (sign * x) / sqrt(128), H[i][j] = (-1)^popcount(i & j)
    float y[HD];
    for (int i = 0; i < HD; ++i) {
        float a = 0.0f;
        for (int j = 0; j < HD; ++j) a += (__builtin_popcount(i & j) & 1 ? -1.0f : 1.0f) * d2_wht_sign(j) * x[j];
        y[i] = a / std::sqrt((float)HD);
    }
    std::copy_n(y, HD, x);
}

// Quantize and reconstruct one group of 32: the reference for k_kv_encode + d_kv_value.
void cpu_quant(const float *y, float *out, int bits, bool nc, bool mid_rise, int n_clip) {
    const float half = mid_rise ? 0.5f * ((1 << bits) - 1) : (float)(1 << (bits - 1));
    const float max_level = mid_rise ? half : half - 1.0f;
    float amax = 0.0f, yy = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(y[i])), yy += y[i] * y[i];
    float best = -INFINITY, best_yc = 0.0f, best_cc = 1.0f, levels[32] = {};
    for (int f = 0; f < n_clip; ++f) {
        const float inv = amax > 0.0f ? max_level / (amax * d2_clip(f)) : 0.0f;
        float l[32], yc = 0.0f, cc = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float u = y[i] * inv;
            int c = (int)(mid_rise ? std::floor(u) : std::nearbyint(u)) + (1 << (bits - 1));
            c = std::min(std::max(c, 0), (1 << bits) - 1);
            l[i] = c - half;
            yc += y[i] * l[i];
            cc += l[i] * l[i];
        }
        const float score = cc > 0.0f ? yc * std::fabs(yc) / cc : 0.0f;
        if (score > best) { best = score; best_yc = yc; best_cc = cc; std::copy_n(l, 32, levels); }
    }
    float d = best_cc > 0.0f ? (nc ? std::sqrt(yy / best_cc) : best_yc / best_cc) : 0.0f;
    d = __half2float(__float2half(d));
    for (int i = 0; i < 32; ++i) out[i] = d * levels[i];
}

double rel_err(const std::vector<float> &a, const std::vector<float> &b) { // ||a - b|| / ||b||
    double d = 0.0, n = 0.0;
    for (size_t i = 0; i < a.size(); ++i) d += (double)(a[i] - b[i]) * (a[i] - b[i]), n += (double)b[i] * b[i];
    return std::sqrt(d / n);
}

std::vector<float> load_f16(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<float> out;
    for (__half h; f.read(reinterpret_cast<char *>(&h), 2);) out.push_back(__half2float(h));
    return out;
}

// Rows of 1024: the F16 caches dumped by --dump-kv (all files of the directory), else gaussian noise.
int selftest_kv(const std::string &dir) {
    std::vector<float> data[2];
    if (dir.empty()) {
        std::mt19937 rng(2);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        for (auto &d : data) {
            d.resize(64 * D2_KV_DIM);
            for (float &x : d) x = gauss(rng);
        }
    } else {
        for (int seq = 0; seq < 64; ++seq)
            for (int slot = 0; slot < 64; ++slot)
                for (int v = 0; v < 2; ++v) {
                    const auto part = load_f16(dir + "/" + std::to_string(seq) + ".kv" + std::to_string(slot) +
                                               (v ? ".v" : ".k"));
                    data[v].insert(data[v].end(), part.begin(), part.end());
                }
        if (data[0].empty()) { fprintf(stderr, "no K/V dumps in %s\n", dir.c_str()); return 1; }
    }
    const int rows = (int)std::min<size_t>(data[0].size() / D2_KV_DIM, 8192);
    const size_t n = (size_t)rows * D2_KV_DIM;
    printf("K/V rows: %d (%s)\n", rows, dir.empty() ? "gaussian" : dir.c_str());
    bool ok = true;

    std::vector<float> rot[2];
    for (int v = 0; v < 2; ++v) {
        data[v].resize(n);
        rot[v] = data[v];
        for (size_t o = 0; o < n; o += HD) cpu_wht(&rot[v][o]);
        Dev d(n);
        d.put(data[v].data(), n);
        d2_wht(d.p, rows * D2_N_KV_HEADS, false, nullptr);
        const double e = rel_err(d.get(n), rot[v]);
        d2_wht(d.p, rows * D2_N_KV_HEADS, true, nullptr);
        const double back = rel_err(d.get(n), data[v]);
        printf("wht %c: device vs CPU rel %.2e, forward+inverse rel %.2e\n", v ? 'V' : 'K', e, back);
        ok = ok && e < 1e-6 && back < 1e-6;
    }
    double dot_err = 0.0, dot_max = 0.0;
    for (int r = 0; r < std::min(rows, 256); ++r) { // q = V head, k = K head of the same row
        float a = 0.0f, b = 0.0f;
        for (int i = 0; i < HD; ++i) {
            a += data[1][(size_t)r * D2_KV_DIM + i] * data[0][(size_t)r * D2_KV_DIM + i];
            b += rot[1][(size_t)r * D2_KV_DIM + i] * rot[0][(size_t)r * D2_KV_DIM + i];
        }
        dot_err = std::max(dot_err, (double)std::fabs(a - b));
        dot_max = std::max(dot_max, (double)std::fabs(a));
    }
    double gram = 0.0; // orthonormality: the basis transforms to an orthonormal set
    std::vector<float> basis(HD * HD, 0.0f);
    for (int i = 0; i < HD; ++i) basis[i * HD + i] = 1.0f;
    Dev db(basis.size());
    db.put(basis.data(), basis.size());
    d2_wht(db.p, HD, false, nullptr);
    const auto w = db.get(basis.size());
    for (int i = 0; i < HD; ++i)
        for (int j = 0; j < HD; ++j) {
            double a = 0.0;
            for (int k = 0; k < HD; ++k) a += (double)w[i * HD + k] * w[j * HD + k];
            gram = std::max(gram, std::fabs(a - (i == j)));
        }
    printf("wht: max|W W^T - I| %.2e, max Q.K change %.2e (max |Q.K| %.2e)\n", gram, dot_err, dot_max);
    ok = ok && gram < 1e-5 && dot_err < 1e-5 * dot_max;

    printf("relative error ||x - x'|| / ||x|| (K: norm-conserving scale, V: least-squares)\n"
           "%-10s %9s %9s %9s %9s %9s %12s\n", "codes", "mid-rise", "mid-tread", "absmax-mr", "absmax-mt",
           "unrot-mr", "device-vs-cpu");
    const std::pair<KvQuant, const char *> formats[] = {{KvQuant::INT8, "int8"}, {KvQuant::K8V4, "k8v4"},
                                                        {KvQuant::K5V3, "k5v3"}, {KvQuant::K4V2, "k4v2"}};
    for (const auto &[q, name] : formats) {
        Dev dk(n), dv(n), ok_(n), ov(n);
        dk.put(rot[0].data(), n);
        dv.put(rot[1].data(), n);
        const size_t kb = rows * d2_kv_row_bytes(q, false), vb = rows * d2_kv_row_bytes(q, true);
        uint8_t *kc, *vc;
        CUDA_OK(cudaMalloc(&kc, kb));
        CUDA_OK(cudaMalloc(&vc, vb));
        int *zero;
        CUDA_OK(cudaMalloc(&zero, 4));
        CUDA_OK(cudaMemset(zero, 0, 4));
        d2_kv_write(q, dk.p, dv.p, kc, vc, zero, rows, nullptr);
        CUDA_OK(cudaFree(zero));
        d2_kv_decode(q, false, kc, rows, ok_.p, nullptr);
        d2_kv_decode(q, true, vc, rows, ov.p, nullptr);
        CUDA_OK(cudaGetLastError());
        const std::vector<float> got[2] = {ok_.get(n), ov.get(n)};
        CUDA_OK(cudaFree(kc));
        CUDA_OK(cudaFree(vc));
        for (int v = 0; v < 2; ++v) {
            const int bits = d2_kv_bits(q, v);
            auto run = [&](const std::vector<float> &x, bool mr, int n_clip) {
                std::vector<float> o(n);
                for (size_t g = 0; g < n; g += 32) cpu_quant(&x[g], &o[g], bits, !v, mr, n_clip);
                return o;
            };
            const auto ref = run(rot[v], d2_mid_rise(bits), D2_N_CLIP);
            const double diff = rel_err(got[v], ref);
            printf("%s %c%-4d %9.5f %9.5f %9.5f %9.5f %9.5f %12.2e\n", name, v ? 'V' : 'K', bits,
                   rel_err(run(rot[v], true, D2_N_CLIP), rot[v]), rel_err(run(rot[v], false, D2_N_CLIP), rot[v]),
                   rel_err(run(rot[v], true, 1), rot[v]), rel_err(run(rot[v], false, 1), rot[v]),
                   rel_err(run(data[v], true, D2_N_CLIP), data[v]), diff);
            ok = ok && diff < 2e-3; // FMA vs separate rounding can flip the clip choice of a rare group
        }
    }
    printf("kv selftest %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
struct Capture { // first and last position of every tag, in the order the tags fire
    std::vector<float> rows; // [tags, 2, H]
    size_t i = 0;
    bool first_chunk = true;
};

void capture(const char *, int, int, float *d_h, int T, cudaStream_t s, void *ctx) {
    Capture &c = *static_cast<Capture *>(ctx);
    if ((c.i + 1) * 2 * H > c.rows.size()) c.rows.resize((c.i + 1) * 2 * H);
    float *dst = &c.rows[c.i++ * 2 * H];
    if (c.first_chunk) CUDA_OK(cudaMemcpyAsync(dst, d_h, H * 4, cudaMemcpyDeviceToHost, s));
    CUDA_OK(cudaMemcpyAsync(dst + H, d_h + (size_t)(T - 1) * H, H * 4, cudaMemcpyDeviceToHost, s));
    CUDA_OK(cudaStreamSynchronize(s));
}

template <class T> void write_bin(const std::string &path, const std::vector<T> &v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(T));
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
}

std::vector<int> parse_ints(std::string s) {
    for (char &c : s)
        if (c == ',') c = ' ';
    std::istringstream in(s);
    std::vector<int> v;
    for (int x; in >> x;) v.push_back(x);
    if (!in.eof()) { fprintf(stderr, "not an integer list: %s\n", s.c_str()); exit(1); }
    return v;
}

size_t vram_free() {
    size_t f = 0, t = 0;
    CUDA_OK(cudaMemGetInfo(&f, &t));
    return f;
}

int usage() {
    fprintf(stderr,
            "usage: tuff-dory2 --model F.d2p --ids FILE [--loops 1..4] [-n N] [-c CTX] [--chunk A,B,..]\n"
            "                  [--kv-quant f16|int8|k8v4|k5v3|k4v2] [--kv-mode per_loop|last_loop]\n"
            "                  [--dump DIR] [--dump-kv DIR] [--nll] [--bench N,N,..]\n"
            "                  [--dump-tag TAG --out F | --swap-tag TAG --swap-in F] [--tag-pos P]\n"
            "                  [--cartridge F.d2c --cart-map F [--cart-scale S]] [--mrc-bench --prompts-file F]\n"
            "       tuff-dory2 --selftest [--kv-dir DIR]\n"
            "  FILE: one sequence of token ids per line. \"prefix | a | b\" prefills the prefix once and continues\n"
            "        it with a, then b. --chunk: prompt chunk sizes, cycled (default 512). -c: context limit.\n"
            "  --dump: write {line}.top1/.logits/.final/.hidden (raw int32/float32) to the existing DIR.\n"
            "  --dump-kv: write the raw KV caches {line}.kv{slot}.k/.v. --nll: next-token negative log likelihood.\n"
            "  --dump-tag: hidden state of TAG[,TAG..] at token P (default -1, the last) of every line, float32 [lines,tags,3072].\n"
            "  --swap-tag: for every row of F, line 1 of FILE with that row in place of the state; prints -n tokens.\n"
            "  --cart-map: per line of FILE \"entry position\" (entry -1 = none); --cart-scale overrides the entries' scale.\n"
            "  --mrc-bench: line 1 of FILE is the question (its text is line 1 of --prompts-file, for routing), the other\n"
            "        lines are the same question behind in-context facts; prints latency and the first token of each.\n"
            "  --bench: speed and VRAM at these cached token counts, using the first line of FILE.\n");
    return 2;
}

// Sum of -log p(next token) over `rows` rows of the last forward; next[r] is the token that followed row r.
bool nll_sum(Dory2Engine &engine, const int *next, int rows, std::vector<float> &batch, double &sum) {
    for (int r = 0; r < rows; r += Dory2Engine::kMaxLogitRows) {
        const int m = std::min(rows - r, Dory2Engine::kMaxLogitRows);
        batch.resize((size_t)m * D2_VOCAB);
        const float *d = engine.logits(r, m);
        if (!d) return false;
        CUDA_OK(cudaMemcpyAsync(batch.data(), d, batch.size() * 4, cudaMemcpyDeviceToHost, engine.stream()));
        CUDA_OK(cudaStreamSynchronize(engine.stream()));
        for (int j = 0; j < m; ++j) {
            const float *row = &batch[(size_t)j * D2_VOCAB];
            const float mx = *std::max_element(row, row + D2_VOCAB);
            double z = 0.0;
            for (int i = 0; i < D2_VOCAB; ++i) z += std::exp(row[i] - mx);
            sum += std::log(z) + mx - row[next[r + j]];
        }
    }
    return true;
}

bool feed(Dory2Engine &engine, const std::vector<int> &ids, int from, int to, int chunk) {
    for (int off = from; off < to; off += std::min(chunk, to - off))
        if (!engine.forward(&ids[off], std::min(chunk, to - off))) return false;
    return true;
}

// Read, replace or add to the hidden state of one tag at one absolute token position.
struct TagOp {
    enum Kind { Read, Replace, Add } kind;
    std::string tag;
    int pos;
    const float *in = nullptr; // host [H]
    float *out = nullptr;      // host [H]
    float *scratch = nullptr;  // device [H]
    int base = 0;              // position of the running chunk's first token
    bool fired = false;
};

void run_tag_op(TagOp &o, const char *tag, float *d_h, int T, cudaStream_t s) {
    if (o.pos < o.base || o.pos >= o.base + T || o.tag != tag) return;
    float *row = d_h + (size_t)(o.pos - o.base) * H;
    if (o.kind == TagOp::Read) {
        CUDA_OK(cudaMemcpyAsync(o.out, row, H * 4, cudaMemcpyDeviceToHost, s));
    } else if (o.kind == TagOp::Replace) {
        CUDA_OK(cudaMemcpyAsync(row, o.in, H * 4, cudaMemcpyHostToDevice, s));
    } else {
        CUDA_OK(cudaMemcpyAsync(o.scratch, o.in, H * 4, cudaMemcpyHostToDevice, s));
        d2_affine(row, row, nullptr, o.scratch, nullptr, nullptr, H, 1, s);
    }
    o.fired = true;
}

void tag_ops(const char *tag, int, int, float *d_h, int T, cudaStream_t s, void *ctx) {
    for (TagOp &o : *static_cast<std::vector<TagOp> *>(ctx)) run_tag_op(o, tag, d_h, T, s);
}

// Prefill ids from an empty state with `ops` applied; false if a tag never fired (wrong name for this K).
bool feed_ops(Dory2Engine &engine, const std::vector<int> &ids, std::vector<TagOp> &ops) {
    const int S = (int)ids.size();
    for (TagOp &op : ops) {
        if (op.pos < 0) op.pos += S;
        if (op.pos < 0 || op.pos >= S) { fprintf(stderr, "tag position outside the prompt\n"); return false; }
    }
    engine.reset();
    for (int base = 0; base < S; base = engine.past()) {
        for (TagOp &op : ops) op.base = base;
        if (!engine.forward_hooked(&ids[base], std::min(Dory2Engine::kMaxChunk, S - base), {tag_ops, &ops})) return false;
    }
    if (cudaStreamSynchronize(engine.stream()) != cudaSuccess) return false;
    for (const TagOp &op : ops)
        if (!op.fired) { fprintf(stderr, "no tag %s at this loop count\n", op.tag.c_str()); return false; }
    return true;
}

std::string tag_name(int id) {
    if (id < 100) return "in_" + std::to_string(id);
    if (id == 100) return "h_in";
    if (id < 1000) return "s" + std::to_string(id - 200);
    if (id < 2000) return "out_" + std::to_string(id - 1000);
    return "l" + std::to_string(id / 1000 - 2) + "_" + std::to_string(id % 1000);
}

// scale * delta of a cartridge entry as a host vector.
std::vector<float> cart_delta(const Dory2CartEntry &e, float scale) {
    std::vector<float> d(H);
    for (int i = 0; i < H; ++i) {
        const uint32_t u = (uint32_t)e.delta_bf16[i] << 16;
        memcpy(&d[i], &u, 4);
        d[i] *= scale;
    }
    return d;
}

// Prefill ids with entry `id` (-1 = none) added at `pos`, then decode n tokens; an entry at the last prompt
// position continues along its chain, one entry per generated token. scale < 0: each entry's own.
bool generate_cart(Dory2Engine &engine, const Dory2Cartridge &cart, const std::vector<int> &ids, int id, int pos,
                   float scale, int n, float *scratch, std::vector<int> &out) {
    const int S = (int)ids.size();
    if (pos < 0) pos += S;
    out.clear();
    for (int step = 0; step < n; ++step) {
        bool ok;
        if (id >= 0) {
            const Dory2CartEntry &e = cart.entries()[id];
            const std::vector<float> d = cart_delta(e, scale < 0.0f ? e.default_scale : scale);
            std::vector<TagOp> op{{TagOp::Add, tag_name(e.inject_tag), pos, d.data(), nullptr, scratch}};
            if (step == 0) {
                ok = feed_ops(engine, ids, op);
            } else {
                op[0].base = engine.past();
                ok = engine.forward_hooked(&out.back(), 1, {tag_ops, &op}) && op[0].fired;
            }
            id = pos == S - 1 + step ? e.chain_next_id : -1;
            ++pos;
        } else if (step == 0) {
            engine.reset();
            ok = feed(engine, ids, 0, S, Dory2Engine::kMaxChunk);
        } else {
            ok = engine.forward(&out.back(), 1);
        }
        const int tok = ok ? engine.argmax_last() : -1;
        if (tok < 0) return false;
        out.push_back(tok);
    }
    return true;
}

template <class T> std::vector<T> read_bin(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    std::vector<T> v(f ? (size_t)f.tellg() / sizeof(T) : 0);
    f.seekg(0);
    if (v.empty() || !f.read(reinterpret_cast<char *>(v.data()), v.size() * sizeof(T))) {
        fprintf(stderr, "cannot read %s\n", path.c_str());
        exit(1);
    }
    return v;
}

// Greedy continuation of the current state; prints the ids.
bool generate(Dory2Engine &engine, size_t si, int n_gen, double &t_dec) {
    int tok = engine.argmax_last();
    printf("seq %zu gen:", si);
    const double t = now_s();
    for (int i = 0; i < n_gen; ++i) {
        if (tok < 0) return false;
        printf(" %d", tok);
        if (i + 1 == n_gen) break;
        if (!engine.forward(&tok, 1)) return false;
        tok = engine.argmax_last();
    }
    t_dec = now_s() - t;
    printf("\n");
    fflush(stdout);
    return true;
}

int bench(Dory2Engine &engine, const std::vector<int> &ids, const std::vector<int> &points, size_t free0) {
    constexpr int kChunk = Dory2Engine::kMaxChunk, kDecode = 64;
    for (int c : points) {
        const int at = std::max(c, 16); // decoding needs a prompt
        if ((size_t)at + kChunk > ids.size() || at < engine.past()) {
            fprintf(stderr, "--bench needs ascending points and %d more ids than the largest\n", kChunk);
            return 1;
        }
        if (!feed(engine, ids, engine.past(), c, kChunk) || !engine.save()) return 1;
        double t = 0.0;
        for (int rep = 0; rep < 2; ++rep) { // the first pass warms up
            if (!engine.rewind()) return 1;
            CUDA_OK(cudaStreamSynchronize(engine.stream()));
            t = now_s();
            if (!feed(engine, ids, c, c + kChunk, kChunk)) return 1;
            CUDA_OK(cudaStreamSynchronize(engine.stream()));
            t = now_s() - t;
        }
        const size_t used = free0 - vram_free();
        if (!engine.rewind() || !feed(engine, ids, c, at, kChunk) || engine.argmax_last() < 0) return 1;
        double t_dec = 0.0;
        if (!generate(engine, 0, kDecode, t_dec) || !engine.rewind()) return 1;
        printf("bench cached %d: prefill %.0f tok/s (chunk %d), decode %.1f tok/s, KV committed %zu MiB, "
               "VRAM %zu MiB\n", c, kChunk / t, kChunk, (kDecode - 1) / t_dec, engine.kv_bytes() >> 20, used >> 20);
        fflush(stdout);
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    std::string model, ids_path, dump, dump_kv, kv_dir;
    KvQuant kvq = KvQuant::F16;
    KvMode mode = KvMode::PerLoop;
    int max_ctx = Dory2Engine::kMaxContext;
    bool run_selftest = false, nll = false;
    std::vector<int> points;
    std::vector<int> chunks{Dory2Engine::kMaxChunk};
    int loops = 4, n_gen = 0, tag_pos = -1;
    float cart_scale = -1.0f;
    bool mrc = false;
    std::string dump_tag, swap_tag, swap_in, out_path, cart_path, cart_map, prompts_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) exit(usage());
            return argv[++i];
        };
        if (a == "--selftest") run_selftest = true;
        else if (a == "--kv-dir") kv_dir = next();
        else if (a == "--kv-quant") {
            const std::string v = next();
            const char *names[] = {"f16", "int8", "k8v4", "k5v3", "k4v2"}; // order of KvQuant
            const auto it = std::find(std::begin(names), std::end(names), v);
            if (it == std::end(names)) return usage();
            kvq = static_cast<KvQuant>(it - std::begin(names));
        } else if (a == "--kv-mode") {
            const std::string v = next();
            if (v != "per_loop" && v != "last_loop") return usage();
            mode = v == "last_loop" ? KvMode::LastLoop : KvMode::PerLoop;
        } else if (a == "-c") max_ctx = atoi(next());
        else if (a == "--nll") nll = true;
        else if (a == "--dump-kv") dump_kv = next();
        else if (a == "--bench") points = parse_ints(next());
        else if (a == "--dump-tag") dump_tag = next();
        else if (a == "--swap-tag") swap_tag = next();
        else if (a == "--swap-in") swap_in = next();
        else if (a == "--out") out_path = next();
        else if (a == "--tag-pos") tag_pos = atoi(next());
        else if (a == "--cartridge") cart_path = next();
        else if (a == "--cart-map") cart_map = next();
        else if (a == "--cart-scale") cart_scale = (float)atof(next());
        else if (a == "--mrc-bench") mrc = true;
        else if (a == "--prompts-file") prompts_path = next();
        else if (a == "--model") model = next();
        else if (a == "--ids") ids_path = next();
        else if (a == "--dump") dump = next();
        else if (a == "--loops") loops = atoi(next());
        else if (a == "-n") n_gen = atoi(next());
        else if (a == "--chunk") chunks = parse_ints(next());
        else return usage();
    }
    if (run_selftest) {
        const int gdp = kv_dir.empty() ? selftest() : 0;
        return selftest_kv(kv_dir) | gdp;
    }
    if (model.empty() || ids_path.empty() || chunks.empty()) return usage();
    for (int c : chunks)
        if (c < 1 || c > Dory2Engine::kMaxChunk) return usage();

    std::vector<std::vector<std::vector<int>>> seqs; // line -> '|' segments
    std::ifstream f(ids_path);
    for (std::string line; std::getline(f, line);) {
        std::vector<std::vector<int>> segments;
        std::istringstream in(line);
        for (std::string part; std::getline(in, part, '|');) {
            auto v = parse_ints(part);
            if (!v.empty()) segments.push_back(v);
        }
        if (!segments.empty()) seqs.push_back(segments);
    }
    if (seqs.empty()) { fprintf(stderr, "no token ids in %s\n", ids_path.c_str()); return 1; }

    const size_t free0 = vram_free();
    size_t free_min = free0;
    Dory2Engine engine;
    double t = now_s();
    if (!engine.load(model, loops, kvq, mode, max_ctx)) return 1;
    printf("loaded in %.1f s, K=%d\n", now_s() - t, loops);

    if (!points.empty()) return bench(engine, seqs[0][0], points, free0);

    auto print_gen = [](size_t i, const std::vector<int> &toks) {
        printf("seq %zu gen:", i);
        for (int x : toks) printf(" %d", x);
        printf("\n");
    };
    if (!dump_tag.empty()) {
        if (out_path.empty()) return usage();
        std::vector<std::string> tags;
        std::istringstream list(dump_tag);
        for (std::string x; std::getline(list, x, ',');) tags.push_back(x);
        std::vector<float> rows(seqs.size() * tags.size() * H);
        for (size_t i = 0; i < seqs.size(); ++i) {
            std::vector<TagOp> ops;
            for (size_t j = 0; j < tags.size(); ++j)
                ops.push_back({TagOp::Read, tags[j], tag_pos, nullptr, &rows[(i * tags.size() + j) * H]});
            if (!feed_ops(engine, seqs[i][0], ops)) return 1;
            if (n_gen > 0) print_gen(i, {engine.argmax_last()});
        }
        write_bin(out_path, rows);
        return 0;
    }
    if (!swap_tag.empty()) {
        const std::vector<float> rows = read_bin<float>(swap_in);
        if (rows.size() % H) { fprintf(stderr, "%s is not float32 [n,%d]\n", swap_in.c_str(), H); return 1; }
        for (size_t i = 0; i < rows.size() / H; ++i) {
            std::vector<TagOp> op{{TagOp::Replace, swap_tag, tag_pos, &rows[i * H]}};
            if (!feed_ops(engine, seqs[0][0], op)) return 1;
            std::vector<int> toks{engine.argmax_last()};
            while ((int)toks.size() < n_gen && engine.forward(&toks.back(), 1)) toks.push_back(engine.argmax_last());
            print_gen(i, toks);
        }
        return 0;
    }
    if (!cart_path.empty()) {
        Dory2Cartridge cart;
        if (!cart.load(cart_path)) return 1;
        float *scratch;
        CUDA_OK(cudaMalloc(&scratch, H * 4));
        std::vector<int> toks;
        if (mrc) {
            std::ifstream pf(prompts_path);
            std::string question;
            if (!std::getline(pf, question)) { fprintf(stderr, "--mrc-bench needs --prompts-file\n"); return 1; }
            constexpr int kReps = 9;
            for (size_t i = 0; i < seqs.size(); ++i) {
                std::vector<double> ms;
                int id = -1;
                for (int rep = 0; rep <= kReps; ++rep) { // rep 0 warms up
                    const double t0 = now_s();
                    if (i == 0) id = cart.route(question, nullptr, 0.0f);
                    if (!generate_cart(engine, cart, seqs[i][0], id, -1, cart_scale, 1, scratch, toks)) return 1;
                    if (rep) ms.push_back((now_s() - t0) * 1e3);
                }
                std::sort(ms.begin(), ms.end());
                printf("mrc line %zu: %zu tokens, entry %d, %.2f ms to first token (median of %d, max %.2f), "
                       "token %d, KV %zu MiB, VRAM %zu MiB\n", i, seqs[i][0].size(), id, ms[kReps / 2], kReps,
                       ms.back(), toks[0], engine.kv_bytes() >> 20, (free0 - vram_free()) >> 20);
            }
            return 0;
        }
        std::ifstream mf(cart_map);
        for (size_t i = 0; i < seqs.size(); ++i) {
            int id, pos;
            if (!(mf >> id >> pos) || id < -1 || id >= (int)cart.entries().size()) {
                fprintf(stderr, "--cart-map needs \"entry position\" for every line\n");
                return 1;
            }
            if (!generate_cart(engine, cart, seqs[i][0], id, pos, cart_scale, std::max(n_gen, 1), scratch, toks)) return 1;
            print_gen(i, toks);
        }
        return 0;
    }

    double nll_total = 0.0;
    size_t nll_count = 0;
    for (size_t si = 0; si < seqs.size(); ++si) {
        const std::vector<int> &ids = seqs[si][0];
        const int S = (int)ids.size();
        engine.reset();
        Capture cap;
        std::vector<int32_t> top1;
        std::vector<float> final_h, last_logits, batch;
        t = now_s();
        for (int off = 0, c = 0; off < S; ++c) {
            const int n = std::min(chunks[c % chunks.size()], S - off);
            cap.i = 0;
            cap.first_chunk = off == 0;
            const bool ok = dump.empty() ? engine.forward(&ids[off], n)
                                         : engine.forward_hooked(&ids[off], n, {capture, &cap});
            if (!ok) { fprintf(stderr, "forward failed\n"); return 1; }
            off += n;
            if (nll) {
                const int m = off < S ? n : n - 1;
                if (!nll_sum(engine, ids.data() + off - n + 1, m, batch, nll_total)) return 1;
                nll_count += m;
            }
            if (dump.empty()) continue;
            final_h.resize((size_t)off * H);
            CUDA_OK(cudaMemcpyAsync(&final_h[(size_t)(off - n) * H], engine.hidden(), (size_t)n * H * 4,
                                    cudaMemcpyDeviceToHost, engine.stream()));
            for (int r = 0; r < n; r += Dory2Engine::kMaxLogitRows) {
                const int m = std::min(n - r, Dory2Engine::kMaxLogitRows);
                batch.resize((size_t)m * D2_VOCAB);
                const float *d = engine.logits(r, m);
                if (!d) return 1;
                CUDA_OK(cudaMemcpyAsync(batch.data(), d, batch.size() * 4, cudaMemcpyDeviceToHost, engine.stream()));
                CUDA_OK(cudaStreamSynchronize(engine.stream()));
                for (int j = 0; j < m; ++j) {
                    const float *row = &batch[(size_t)j * D2_VOCAB];
                    top1.push_back((int32_t)(std::max_element(row, row + D2_VOCAB) - row));
                }
                last_logits.assign(batch.end() - D2_VOCAB, batch.end());
            }
        }
        CUDA_OK(cudaStreamSynchronize(engine.stream()));
        const double t_prompt = now_s() - t;
        if (!dump.empty()) {
            const std::string stem = dump + "/" + std::to_string(si);
            write_bin(stem + ".top1", top1);
            write_bin(stem + ".logits", last_logits);
            write_bin(stem + ".final", final_h);
            write_bin(stem + ".hidden", cap.rows);
        }
        for (int slot = 0; !dump_kv.empty(); ++slot) {
            std::vector<uint8_t> k, v;
            if (!engine.kv_read(slot, k, v)) break;
            const std::string stem = dump_kv + "/" + std::to_string(si) + ".kv" + std::to_string(slot);
            write_bin(stem + ".k", k);
            write_bin(stem + ".v", v);
        }
        if (n_gen > 0 && seqs[si].size() == 1) {
            double t_dec = 0.0;
            if (!generate(engine, si, n_gen, t_dec)) return 1;
            printf("seq %zu: prompt %d tok %.1f ms", si, S, t_prompt * 1e3);
            if (n_gen > 1) printf(", decode %.1f tok/s", (n_gen - 1) / t_dec);
            printf("\n");
        } else if (n_gen > 0) {
            if (!engine.save()) return 1;
            for (size_t q = 1; q < seqs[si].size(); ++q) {
                const std::vector<int> &more = seqs[si][q];
                double t_dec = 0.0;
                if (!engine.rewind() || !feed(engine, more, 0, (int)more.size(), Dory2Engine::kMaxChunk) ||
                    !generate(engine, si, n_gen, t_dec)) return 1;
            }
            printf("seq %zu: prefix %d tok %.1f ms\n", si, S, t_prompt * 1e3);
            fflush(stdout);
        }
        free_min = std::min(free_min, vram_free()); // KV only grows, nothing is freed before exit
    }
    if (nll) printf("nll %.6f over %zu tokens: ppl %.4f\n", nll_total / nll_count, nll_count,
                    std::exp(nll_total / nll_count));
    printf("peak VRAM (device free drop since start) %zu MiB\n", (free0 - free_min) >> 20);
    return 0;
}
