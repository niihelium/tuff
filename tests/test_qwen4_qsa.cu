// Focused CPU-reference vs GPU-kernel parity test for the Qwen4 QSA indexer:
//   1. indexer append + 4-token block pooling (RMSNorm + RoPE at block start)
//   2. indexer block scoring (4 heads x 128 dims, relu per head, summed)
//   3. block top-k selection (512 blocks, tie -> lowest index, ascending cells,
//      incomplete tail appended, identity when n_kv <= 2051)
// Uses the exact kernels included by src/qwen4_gpu.cu (include/qwen4_qsa.cuh).
#include "qwen4_qsa.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>

static uint32_t g_rng = 0x1234abcdU;
static uint32_t xr(void) { uint32_t x = g_rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; g_rng = x; return x; }
static float frand(void) { return ((float)(int32_t)(xr() & 0xffffU) - 32768.0f) / 32768.0f; }

#define CHECK_CUDA(call) do { \
    cudaError_t e_ = (call); \
    if (e_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
        exit(2); \
    } \
} while (0)

// ---------------- CPU reference ----------------
static void ref_append(const std::vector<float>& raw, int n_tok,
                       const std::vector<float>& gamma,
                       std::vector<float>& pooled, float eps, float rope_base) {
    const int D = QSA_IDX_DIM;
    std::vector<float> tail((QSA_IDX_BLOCK - 1) * D, 0.0f);
    int n_blocks = n_tok / QSA_IDX_BLOCK;
    pooled.assign((size_t)n_blocks * D, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        int slot = t & (QSA_IDX_BLOCK - 1);
        const float* r = &raw[(size_t)t * D];
        if (slot < QSA_IDX_BLOCK - 1)
            for (int d = 0; d < D; ++d) tail[(size_t)slot * D + d] = r[d];
        else {
            std::vector<double> mean(D);
            for (int d = 0; d < D; ++d) {
                double s = 0.0;
                for (int j = 0; j < QSA_IDX_BLOCK - 1; ++j) s += (double)tail[(size_t)j * D + d];
                s += (double)r[d];
                mean[d] = s / (double)QSA_IDX_BLOCK;
            }
            double ss = 0.0;
            for (int d = 0; d < D; ++d) ss += mean[d] * mean[d];
            double inv = 1.0 / sqrt(ss / (double)D + (double)eps);
            std::vector<double> y(D);
            for (int d = 0; d < D; ++d) y[d] = mean[d] * inv * (double)gamma[d];
            int b = t / QSA_IDX_BLOCK;
            float* prow = &pooled[(size_t)b * D];
            for (int d = 0; d < D; ++d) prow[d] = (float)y[d];
            int rot_pos = b * QSA_IDX_BLOCK;
            for (int d = 0; d < 32; ++d) {
                double freq = (double)rot_pos / pow((double)rope_base, (2.0 * (double)d) / 64.0);
                double cs = cos(freq), sn = sin(freq);
                double a = y[d], z = y[d + 32];
                prow[d]      = (float)(a * cs - z * sn);
                prow[d + 32] = (float)(a * sn + z * cs);
            }
        }
    }
}

static void ref_scores(const std::vector<float>& pooled, const float* qi, int cg, int stride,
                       std::vector<double>& out) {
    const int D = QSA_IDX_DIM;
    out.assign(cg, 0.0);
    for (int b = 0; b < cg; ++b) {
        double sum = 0.0;
        for (int h = 0; h < QSA_IDX_HEADS; ++h) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d)
                dot += (double)pooled[(size_t)b * D + d] * (double)qi[h * D + d];
            if (dot > 0.0) sum += dot;
        }
        out[b] = sum;
    }
}

static void ref_select(const std::vector<float>& scores, int cg, int tail,
                       std::vector<int>& ids) {
    ids.clear();
    if (cg <= QSA_TOPK_BLOCKS) {
        int n_kv = cg * QSA_IDX_BLOCK + tail;
        for (int i = 0; i < n_kv; ++i) ids.push_back(i);
        return;
    }
    std::vector<int> order(cg);
    for (int b = 0; b < cg; ++b) order[b] = b;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        float sa = scores[a], sb = scores[b];
        bool na = std::isnan(sa), nb = std::isnan(sb);
        if (na || nb) {
            if (na != nb) return !na; /* NaN sorts lowest (never selected) */
            return a < b;
        }
        if (sa != sb) return sa > sb;
        return a < b;
    });
    std::vector<int> sel(order.begin(), order.begin() + QSA_TOPK_BLOCKS);
    std::sort(sel.begin(), sel.end());
    for (int b : sel)
        for (int c = 0; c < QSA_IDX_BLOCK; ++c) ids.push_back(b * QSA_IDX_BLOCK + c);
    for (int i = 0; i < tail; ++i) ids.push_back(cg * QSA_IDX_BLOCK + i);
}

// ---------------- test 1: append + pooling ----------------
static int test_append(void) {
    const int D = QSA_IDX_DIM;
    const int n_tok = 41;              // 10 completed blocks + 1 tail cell
    std::vector<float> raw((size_t)n_tok * D);
    for (auto& v : raw) v = 0.7f * frand();
    std::vector<float> gamma(D);
    for (int d = 0; d < D; ++d) gamma[d] = 0.8f + 0.4f * fabsf(frand());
    float eps = 1e-6f, rope_base = 1e7f;

    std::vector<float> ref_pooled;
    ref_append(raw, n_tok, gamma, ref_pooled, eps, rope_base);

    float *d_raw = nullptr, *d_gamma = nullptr, *d_tail = nullptr, *d_pooled = nullptr;
    CHECK_CUDA(cudaMalloc(&d_raw, raw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gamma, gamma.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tail, (size_t)(QSA_IDX_BLOCK - 1) * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pooled, ref_pooled.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_raw, raw.data(), raw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gamma, gamma.data(), gamma.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_tail, 0, (size_t)(QSA_IDX_BLOCK - 1) * D * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_pooled, 0, ref_pooled.size() * sizeof(float)));

    // Run as one batch of 41 tokens.
    k_qsa_indexer_append<<<1, D>>>(d_raw, n_tok, nullptr, 0, d_gamma, d_tail, d_pooled, eps, rope_base);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> got(ref_pooled.size());
    CHECK_CUDA(cudaMemcpy(got.data(), d_pooled, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        float tol = 5e-4f * fmaxf(1.0f, fabsf(ref_pooled[i]));
        if (fabsf(got[i] - ref_pooled[i]) > tol) {
            if (bad < 4) printf("  [append] mismatch b=%zu d=%zu got=%g ref=%g\n", i / D, i % D, got[i], ref_pooled[i]);
            bad++;
        }
    }
    // Also run split into 3 appends (13 + 12 + 16 tokens) to exercise tail state
    // across calls crossing block boundaries.
    CHECK_CUDA(cudaMemset(d_tail, 0, (size_t)(QSA_IDX_BLOCK - 1) * D * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_pooled, 0, ref_pooled.size() * sizeof(float)));
    int cuts[3] = {13, 12, 16};
    int off = 0;
    for (int c = 0; c < 3; ++c) {
        k_qsa_indexer_append<<<1, D>>>(d_raw + (size_t)off * D, cuts[c], nullptr, off, d_gamma, d_tail, d_pooled, eps, rope_base);
        off += cuts[c];
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(got.data(), d_pooled, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int bad_split = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        float tol = 5e-4f * fmaxf(1.0f, fabsf(ref_pooled[i]));
        if (fabsf(got[i] - ref_pooled[i]) > tol) bad_split++;
    }
    printf("[qwen4-qsa-test] append+pool (one batch / split): %s / %s\n",
           bad ? "FAIL" : "PASS", bad_split ? "FAIL" : "PASS");
    cudaFree(d_raw); cudaFree(d_gamma); cudaFree(d_tail); cudaFree(d_pooled);
    return bad + bad_split;
}

// ---------------- test 2+3: scoring + selection ----------------
static int test_scores_select(void) {
    const int D = QSA_IDX_DIM;
    const int max_blocks = 8200;
    const int nq = 8;
    std::vector<float> pooled((size_t)max_blocks * D);
    for (auto& v : pooled) v = frand();
    std::vector<float> qi((size_t)nq * QSA_IDX_HEADS * D);
    for (auto& v : qi) v = frand();

    float *d_pooled = nullptr, *d_qi = nullptr, *d_scores = nullptr;
    int *d_ids = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pooled, pooled.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_qi, qi.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scores, (size_t)nq * max_blocks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, (size_t)nq * (QSA_TOPK_CELLS + QSA_IDX_BLOCK) * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d_pooled, pooled.data(), pooled.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qi, qi.data(), qi.size() * sizeof(float), cudaMemcpyHostToDevice));

    int bad = 0;
    // Two position bands: near the identity boundary (tail 0..3 tested across
    // nq) and long context (~8192 blocks).
    int bases[2] = {2051, 32760};
    for (int band = 0; band < 2; ++band) {
        int pos_base = bases[band];
        int cg_max = (pos_base + nq) / QSA_IDX_BLOCK;
        if (cg_max > max_blocks) cg_max = max_blocks;
        int gb = (cg_max + 7) / 8;
        if (gb > 256) gb = 256;
        CHECK_CUDA(cudaMemset(d_scores, 0, (size_t)nq * max_blocks * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_ids, 0x5a, (size_t)nq * (QSA_TOPK_CELLS + QSA_IDX_BLOCK) * sizeof(int)));
        k_qsa_block_scores<<<dim3(gb, nq), 256>>>(d_pooled, d_qi, nullptr, pos_base, nq, max_blocks, d_scores);
        k_qsa_block_topk<<<nq, 256>>>(d_scores, max_blocks, nullptr, pos_base, d_ids, QSA_TOPK_CELLS + QSA_IDX_BLOCK);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> h_scores((size_t)nq * max_blocks);
        std::vector<int> h_ids((size_t)nq * (QSA_TOPK_CELLS + QSA_IDX_BLOCK));
        CHECK_CUDA(cudaMemcpy(h_scores.data(), d_scores, h_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));

        for (int q = 0; q < nq; ++q) {
            int pos = pos_base + q;
            int n_kv = pos + 1;
            int cg = n_kv / QSA_IDX_BLOCK;
            int tail = n_kv - cg * QSA_IDX_BLOCK;
            const float* qrow = &qi[(size_t)q * QSA_IDX_HEADS * D];
            std::vector<double> rs;
            ref_scores(pooled, qrow, cg, max_blocks, rs);
            for (int b = 0; b < cg; ++b) {
                float got = h_scores[(size_t)q * max_blocks + b];
                float tol = 3e-3f * fmaxf(1.0f, (float)fabs(rs[b]));
                if (fabsf(got - (float)rs[b]) > tol) {
                    if (bad < 4) printf("  [score] band=%d q=%d b=%d got=%g ref=%g\n", band, q, b, got, (float)rs[b]);
                    bad++;
                }
            }
            // Reference selection from GPU scores (validates the top-k kernel
            // exactly, independent of score rounding).
            std::vector<float> gs(cg);
            for (int b = 0; b < cg; ++b) gs[b] = h_scores[(size_t)q * max_blocks + b];
            std::vector<int> ref_ids;
            ref_select(gs, cg, tail, ref_ids);
            const int* gids = &h_ids[(size_t)q * (QSA_TOPK_CELLS + QSA_IDX_BLOCK)];
            if ((int)ref_ids.size() != QSA_TOPK_BLOCKS * QSA_IDX_BLOCK + tail && cg > QSA_TOPK_BLOCKS) {
                if (bad < 4) printf("  [select] bad test size\n");
                bad++;
            }
            for (size_t i = 0; i < ref_ids.size(); ++i) {
                if (gids[i] != ref_ids[i]) {
                    if (bad < 4) printf("  [select] band=%d q=%d i=%zu got=%d ref=%d cg=%d tail=%d\n",
                                        band, q, i, gids[i], ref_ids[i], cg, tail);
                    bad++;
                    break;
                }
            }
            // CPU reference selection from CPU scores should agree too (random data).
            std::vector<float> cs(cg);
            for (int b = 0; b < cg; ++b) cs[b] = (float)rs[b];
            std::vector<int> ref_ids2;
            ref_select(cs, cg, tail, ref_ids2);
            for (size_t i = 0; i < ref_ids2.size(); ++i) {
                if (gids[i] != ref_ids2[i]) {
                    if (bad < 4) printf("  [select-ref] band=%d q=%d i=%zu got=%d ref=%d\n",
                                        band, q, i, gids[i], ref_ids2[i]);
                    bad++;
                    break;
                }
            }
        }
    }
    printf("[qwen4-qsa-test] block scores + top-k selection: %s\n", bad ? "FAIL" : "PASS");
    cudaFree(d_pooled); cudaFree(d_qi); cudaFree(d_scores); cudaFree(d_ids);
    return bad;
}

// ---------------- test 4: tie rules, identity, negative scores ----------------
static int test_ties_and_identity(void) {
    const int max_blocks = 1024;
    const int cg = 600;                 // pos = 4*600 - 1 = 2399 -> n_kv=2400 (tail 0)
    const int pos = cg * QSA_IDX_BLOCK - 1;
    const int stride = QSA_TOPK_CELLS + QSA_IDX_BLOCK;
    int bad = 0;

    float *d_scores = nullptr;
    int *d_ids = nullptr;
    CHECK_CUDA(cudaMalloc(&d_scores, (size_t)max_blocks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, (size_t)stride * sizeof(int)));

    // Patterns:
    //  0: all equal -> blocks 0..511
    //  1: first 100 = 10, rest = 1 -> first 100 + blocks 100..511
    //  2: negative values, unique-ish with repeated ties at the cutoff
    //  3: NaNs and -0.0/+0.0
    for (int pat = 0; pat < 4; ++pat) {
        std::vector<float> sc(max_blocks, 0.0f);
        if (pat == 0) for (int b = 0; b < cg; ++b) sc[b] = 1.0f;
        else if (pat == 1) for (int b = 0; b < cg; ++b) sc[b] = (b < 100) ? 10.0f : 1.0f;
        else if (pat == 2) for (int b = 0; b < cg; ++b) sc[b] = (float)(-(b % 7)) - 0.5f;
        else {
            for (int b = 0; b < cg; ++b) {
                if (b < 10) sc[b] = std::numeric_limits<float>::quiet_NaN();
                else if (b < 200) sc[b] = -0.0f;
                else if (b < 300) sc[b] = 0.0f;
                else sc[b] = (float)(b % 3) - 1.0f;
            }
        }
        CHECK_CUDA(cudaMemcpy(d_scores, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_ids, 0x7f, (size_t)stride * sizeof(int)));
        k_qsa_block_topk<<<1, 256>>>(d_scores, max_blocks, nullptr, pos, d_ids, stride);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<int> got(stride);
        CHECK_CUDA(cudaMemcpy(got.data(), d_ids, got.size() * sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<int> ref;
        ref_select(sc, cg, 0, ref);
        for (size_t i = 0; i < ref.size(); ++i) {
            if (got[i] != ref[i]) {
                if (bad < 4) printf("  [tie pat %d] i=%zu got=%d ref=%d\n", pat, i, got[i], ref[i]);
                bad++;
                break;
            }
        }
    }

    // Identity: n_kv = 2051 (cg=512, tail=3) at pos=2050.  Both score and
    // select kernels must no-op; sentinel ids/scores stay untouched.
    const int id_pos = 2050; // n_kv=2051 -> cg=512, tail 3 (identity)
    std::vector<float> sent_sc(max_blocks, 1234.5f);
    CHECK_CUDA(cudaMemcpy(d_scores, sent_sc.data(), sent_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_ids, 0x7f, (size_t)stride * sizeof(int)));
    k_qsa_block_scores<<<dim3(64, 1), 256>>>(d_scores, d_scores, nullptr, id_pos, 1, max_blocks, d_scores);
    // (score kernel reads pooled pointer; point it at valid memory is enough
    // because cg <= 512 returns before reading.  Use d_scores for both.)
    k_qsa_block_topk<<<1, 256>>>(d_scores, max_blocks, nullptr, id_pos, d_ids, stride);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<int> h_ids(stride);
    CHECK_CUDA(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
    int untouched = 1;
    for (int i = 0; i < stride; ++i) if (h_ids[i] != 0x7f7f7f7f) { untouched = 0; break; }
    if (!untouched) { printf("  [identity] topk wrote ids for identity context\n"); bad++; }
    printf("[qwen4-qsa-test] tie rules + identity no-op: %s\n", bad ? "FAIL" : "PASS");
    cudaFree(d_scores); cudaFree(d_ids);
    return bad;
}

int main(void) {
    int bad = 0;
    bad += test_append();
    bad += test_scores_select();
    bad += test_ties_and_identity();
    printf("[qwen4-qsa-test] %s (%d bad)\n", bad ? "OVERALL FAIL" : "OVERALL PASS", bad);
    return bad ? 1 : 0;
}
