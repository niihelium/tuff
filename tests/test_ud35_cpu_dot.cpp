// UD3.5 CPU IQ3_S / IQ4_XS / IQ4_NL dot-kernel test against FP32 dequant reference.
// Build & run (from repo root):
//   g++ -std=gnu++20 -O3 -march=znver3 -Wno-subobject-linkage -Isrc tests/test_ud35_cpu_dot.cpp -o /tmp/test_ud35_cpu_dot -lpthread && /tmp/test_ud35_cpu_dot
#include "cpu_miss_pool.cpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace leanlab;

static std::mt19937 rng(35);
static long n_checks = 0, n_bad = 0;
static float g_max_rel_ref = 0.0f;
static float g_max_rel_orig = 0.0f;
static double g_l2_err = 0.0, g_l2_ref = 0.0;
static long n_nans = 0;

static const char *kQtName(uint32_t qt) {
    return qt == QT_IQ3_S ? "IQ3_S" : qt == QT_IQ4_XS ? "IQ4_XS" :
           qt == QT_IQ4_NL ? "IQ4_NL" : "?";
}

static void dequant_row(uint32_t qt, const uint8_t *row, int n, float *out) {
    if (qt == QT_IQ3_S) dequant_iq3_s_row(row, n, 0, out);
    else if (qt == QT_IQ4_XS) dequant_iq4_xs_row(row, n, 0, out);
    else dequant_iq4_nl_row(row, n, 0, out);
}

static void dequant_q8k(const block_q8_K *y, int n, float *out) {
    for (int b = 0; b < n / kQK_K; ++b) {
        const float d = y[b].d;
        for (int j = 0; j < kQK_K; ++j) out[b * kQK_K + j] = d * static_cast<float>(y[b].qs[j]);
    }
}

static void set_valid_scales(uint32_t qt, std::vector<uint8_t> &rows, size_t rb) {
    const size_t bb = qt == QT_IQ3_S ? 110 : qt == QT_IQ4_XS ? 136 : 18;
    const size_t blocks_per_row = rb / bb;
    for (size_t off = 0; off < rows.size(); off += bb) {
        (void)blocks_per_row;
        const uint16_t dh = fp32_to_fp16(std::uniform_real_distribution<float>(1e-2f, 0.5f)(rng));
        std::memcpy(&rows[off], &dh, 2);
    }
}

static void check_dot(uint32_t qt, int n, const uint8_t *rows, int nr, const char *what) {
    const int nt = 4;
    const size_t rb = q4_ggml_row_bytes(qt, n);
    std::vector<block_q8_K> y(static_cast<size_t>(nt) * (n / kQK_K));
    std::vector<Q80Act> y0(nt);
    std::vector<float> x_orig(static_cast<size_t>(nt) * n);
    std::vector<float> x_q8(static_cast<size_t>(nt) * n);
    for (int t = 0; t < nt; ++t) {
        float *xp = x_orig.data() + static_cast<size_t>(t) * n;
        for (int i = 0; i < n; ++i) xp[i] = std::normal_distribution<float>(0.0f, 1.0f)(rng);
        quantize_row_q8_K(xp, y.data() + static_cast<size_t>(t) * (n / kQK_K), n);
        dequant_q8k(y.data() + static_cast<size_t>(t) * (n / kQK_K), n,
                    x_q8.data() + static_cast<size_t>(t) * n);
        quantize_row_q8_0(xp, &y0[t], n);
    }
    std::vector<float> w(n);
    std::vector<float> got(static_cast<size_t>(nt));
    const block_q8_K *yk[4];
    const Q80Act *y0p[4];
    for (int t = 0; t < nt; ++t) {
        yk[t] = y.data() + static_cast<size_t>(t) * (n / kQK_K);
        y0p[t] = &y0[t];
    }
    for (int r = 0; r < nr; ++r) {
        const uint8_t *row = rows + static_cast<size_t>(r) * rb;
        dequant_row(qt, row, n, w.data());
        for (int i = 0; i < n; ++i) if (!std::isfinite(w[i])) ++n_nans;
        dot_row_dispatch(qt, n, row, yk, y0p, nt, got.data());
        for (int t = 0; t < nt; ++t) {
            double ref = 0.0, ref_orig = 0.0;
            const float *xp = x_q8.data() + static_cast<size_t>(t) * n;
            const float *xo = x_orig.data() + static_cast<size_t>(t) * n;
            for (int i = 0; i < n; ++i) {
                ref += static_cast<double>(w[i]) * xp[i];
                ref_orig += static_cast<double>(w[i]) * xo[i];
            }
            const float gv = got[t];
            if (!std::isfinite(gv)) { ++n_nans; ++n_bad; }
            const float rref = static_cast<float>(ref);
            const float rorig = static_cast<float>(ref_orig);
            const float err_ref = std::fabs(gv - rref);
            const float err_orig = std::fabs(gv - rorig);
            const float rel_ref = err_ref / std::max(std::fabs(rref), 1e-3f);
            const float rel_orig = err_orig / std::max(std::fabs(rorig), 1e-3f);
            if (rel_ref > g_max_rel_ref) g_max_rel_ref = rel_ref;
            if (rel_orig > g_max_rel_orig) g_max_rel_orig = rel_orig;
            g_l2_err += err_orig * static_cast<double>(err_orig);
            g_l2_ref += static_cast<double>(rorig) * rorig;
            ++n_checks;
            if (!(rel_ref < 1e-3f)) {
                if (n_bad++ < 10)
                    printf("BAD %s qt=%s n=%d r=%d t=%d got=%g ref=%g rel=%g\n",
                           what, kQtName(qt), n, r, t, gv, rref, rel_ref);
            }
        }
    }

    // Multi-token dispatch (T=1..8) must be bit-identical to T=1 per token.
    for (int nt_use : {1, 2, 3, 4, 5, 6, 7, 8}) {
        const block_q8_K *ym[8];
        const Q80Act *y0m[8];
        for (int t = 0; t < nt_use; ++t) {
            ym[t] = y.data() + static_cast<size_t>(t % nt) * (n / kQK_K);
            y0m[t] = &y0[t % nt];
        }
        for (int r = 0; r < nr; ++r) {
            const uint8_t *row = rows + static_cast<size_t>(r) * rb;
            std::vector<float> gotm(nt_use), refm(nt_use);
            dot_row_dispatch(qt, n, row, ym, y0m, nt_use, gotm.data());
            for (int t = 0; t < nt_use; ++t) {
                const block_q8_K *yk1[1] = {ym[t]};
                const Q80Act *y01[1] = {y0m[t]};
                dot_row_dispatch(qt, n, row, yk1, y01, 1, &refm[t]);
            }
            if (std::memcmp(gotm.data(), refm.data(), gotm.size() * sizeof(float)) != 0) {
                if (n_bad++ < 10)
                    printf("MULTI-T MISMATCH %s qt=%s n=%d r=%d nt=%d\n",
                           what, kQtName(qt), n, r, nt_use);
            }
        }
    }

    // dot_tile prefill path (1..4 rows, 1..64 tokens) must be bit-identical to
    // per-token dot_row_dispatch.
    const int tile_nr = std::min(nr, kPfRows);
    for (int nr_tile = 1; nr_tile <= tile_nr; ++nr_tile) {
        for (int nt_tile : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 64}) {
            std::vector<block_q8_K> yt(static_cast<size_t>(nt_tile) * (n / kQK_K));
            for (int t = 0; t < nt_tile; ++t) {
                std::memcpy(yt.data() + static_cast<size_t>(t) * (n / kQK_K),
                            y.data() + static_cast<size_t>(t % nt) * (n / kQK_K),
                            sizeof(block_q8_K) * (n / kQK_K));
            }
            std::vector<int> tok(nt_tile);
            for (int t = 0; t < nt_tile; ++t) tok[t] = nt_tile - 1 - t;
            std::vector<float> tile(static_cast<size_t>(nr_tile) * nt_tile);
            std::vector<float> direct(tile.size());
            dot_tile(qt, n, rows, rb, nr_tile, yt.data(), y0.data(), tok.data(), nt_tile,
                     tile.data(), nt_tile);
            for (int r = 0; r < nr_tile; ++r) {
                for (int t = 0; t < nt_tile; ++t) {
                    const int s = tok[t];
                    const block_q8_K *yk1[1] = {yt.data() + static_cast<size_t>(s) * (n / kQK_K)};
                    const Q80Act *y01[1] = {&y0[s % nt]};
                    dot_row_dispatch(qt, n, rows + static_cast<size_t>(r) * rb, yk1, y01, 1,
                                     &direct[static_cast<size_t>(r) * nt_tile + t]);
                }
            }
            if (std::memcmp(tile.data(), direct.data(), tile.size() * sizeof(float)) != 0) {
                if (n_bad++ < 10)
                    printf("TILE MISMATCH %s qt=%s n=%d nr=%d nt=%d\n",
                           what, kQtName(qt), n, nr_tile, nt_tile);
            }
        }
    }
}

// Minimal GGUF header/tensor-table reader for real-row checks.
struct GgufTensor {
    std::string name;
    uint32_t qtype = 0;
    std::vector<uint64_t> dims;
    uint64_t offset = 0;
};

static bool read_u32(FILE *f, uint32_t &v) { return std::fread(&v, 4, 1, f) == 1; }
static bool read_u64(FILE *f, uint64_t &v) { return std::fread(&v, 8, 1, f) == 1; }

static bool read_str(FILE *f, std::string &s) {
    uint64_t n = 0;
    if (!read_u64(f, n) || n > (1ULL << 20)) return false;
    s.resize(static_cast<size_t>(n));
    return n == 0 || std::fread(s.data(), 1, static_cast<size_t>(n), f) == n;
}

static bool skip_gguf_val(FILE *f, uint32_t vt) {
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (vt < 13 && sz[vt] > 0) return std::fseek(f, sz[vt], SEEK_CUR) == 0;
    if (vt == 8) {
        uint64_t n = 0;
        if (!read_u64(f, n)) return false;
        return std::fseek(f, static_cast<long>(n), SEEK_CUR) == 0;
    }
    if (vt == 9) {
        uint32_t et = 0; uint64_t n = 0;
        if (!read_u32(f, et) || !read_u64(f, n)) return false;
        for (uint64_t i = 0; i < n; ++i) if (!skip_gguf_val(f, et)) return false;
        return true;
    }
    return false;
}

static bool parse_gguf_tensors(const char *path, std::vector<GgufTensor> &out,
                               uint64_t &data_off) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return false;
    char magic[4];
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0 ||
        !read_u32(f, ver) || !read_u64(f, n_tensors) || !read_u64(f, n_kv)) {
        std::fclose(f); return false;
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!read_str(f, key) || !read_u32(f, vt)) { std::fclose(f); return false; }
        if (key == "general.alignment" && vt == 4) {
            uint32_t a = 0;
            if (!read_u32(f, a)) { std::fclose(f); return false; }
            alignment = a;
        } else if (!skip_gguf_val(f, vt)) {
            std::fclose(f); return false;
        }
    }
    out.clear();
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        uint32_t nd = 0;
        if (!read_str(f, t.name) || !read_u32(f, nd) || nd > 8) { std::fclose(f); return false; }
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) if (!read_u64(f, t.dims[d])) { std::fclose(f); return false; }
        if (!read_u32(f, t.qtype) || !read_u64(f, t.offset)) { std::fclose(f); return false; }
        out.push_back(std::move(t));
    }
    const uint64_t pos = static_cast<uint64_t>(std::ftell(f));
    data_off = (pos + alignment - 1) / alignment * alignment;
    std::fclose(f);
    return true;
}

static void check_real_rows(const char *gguf_path) {
    std::vector<GgufTensor> ts;
    uint64_t data_off = 0;
    if (!parse_gguf_tensors(gguf_path, ts, data_off)) {
        printf("WARN: cannot parse %s; real-row checks skipped\n", gguf_path);
        return;
    }
    FILE *f = std::fopen(gguf_path, "rb");
    if (!f) { printf("WARN: cannot open %s\n", gguf_path); return; }
    struct Case { const char *tensor; uint32_t qt; int n; const int *rows; int nrows; };
    static const int r_nl[]   = {0, 1, 1000, 151643, 248319};
    static const int r_iq3s[] = {0, 5, 511, 512 * 37 + 9, 512 * 255 + 511};
    static const int r_iq4xs[] = {0, 7, 511, 512 * 91 + 3, 512 * 255 + 511};
    const Case cases[] = {
        {"token_embd.weight",          QT_IQ4_NL, 2048, r_nl,    5},
        {"blk.0.ffn_gate_exps.weight",  QT_IQ3_S, 2048, r_iq3s,  5},
        {"blk.24.ffn_gate_exps.weight", QT_IQ4_XS, 2048, r_iq4xs, 5},
    };
    for (const auto &c : cases) {
        const GgufTensor *t = nullptr;
        for (const auto &x : ts) if (x.name == c.tensor) { t = &x; break; }
        if (!t) { printf("WARN: tensor %s missing; skipped\n", c.tensor); continue; }
        if (t->qtype != c.qt || static_cast<int>(t->dims[0]) != c.n) {
            printf("WARN: tensor %s qtype=%u dim0=%llu unexpected; skipped\n", c.tensor,
                   t->qtype, (unsigned long long)t->dims[0]);
            continue;
        }
        const size_t rb = q4_ggml_row_bytes(c.qt, c.n);
        std::vector<uint8_t> rows(rb * c.nrows);
        for (int i = 0; i < c.nrows; ++i) {
            const uint64_t off = data_off + t->offset + static_cast<uint64_t>(c.rows[i]) * rb;
            if (fseeko(f, static_cast<off_t>(off), SEEK_SET) != 0 ||
                std::fread(rows.data() + static_cast<size_t>(i) * rb, 1, rb, f) != rb) {
                printf("ERROR: short read %s row %d\n", c.tensor, c.rows[i]);
                ++n_bad;
                continue;
            }
        }
        std::vector<float> w(c.n);
        dequant_row(c.qt, rows.data(), c.n, w.data());
        bool any_nonzero = false;
        for (float v : w) if (v != 0.0f) { any_nonzero = true; break; }
        if (!any_nonzero) { printf("ERROR: %s dequantized row all zero\n", c.tensor); ++n_bad; }
        check_dot(c.qt, c.n, rows.data(), c.nrows, c.tensor);
    }
    std::fclose(f);
}

int main(int argc, char **argv) {
    for (uint32_t qt : {QT_IQ3_S, QT_IQ4_XS, QT_IQ4_NL}) {
        for (int n : {Q4_N_EMBD, Q4_INTER}) {
            const size_t rb = q4_ggml_row_bytes(qt, n);
            for (int it = 0; it < 4; ++it) {
                std::vector<uint8_t> rows(rb * 4);
                for (auto &b : rows) b = static_cast<uint8_t>(rng());
                set_valid_scales(qt, rows, rb);
                check_dot(qt, n, rows.data(), 4, "random");
            }
        }
    }
    const char *real_path = argc > 1 ? argv[1]
        : "/run/media/nii/pohjola/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf";
    check_real_rows(real_path);

    const float l2_rel = static_cast<float>(std::sqrt(g_l2_err / std::max(g_l2_ref, 1e-30)));
    printf("checks=%ld mismatches=%ld nans=%ld\n", n_checks, n_bad, n_nans);
    printf("max_rel_err vs FP32 dequant (Q8_K-dequant activation) = %.3e\n", g_max_rel_ref);
    printf("max_rel_err vs FP32 x_orig = %.3e, relative L2 err = %.3e\n", g_max_rel_orig, l2_rel);
    if (n_bad != 0 || n_nans != 0 || g_max_rel_ref >= 1e-2f || l2_rel >= 1e-2f) {
        printf("FAIL\n");
        return 1;
    }
    printf("PASS\n");
    return 0;
}
