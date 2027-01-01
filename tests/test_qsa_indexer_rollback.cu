// QSA indexer rollback: rejected speculative rows must not leak into pooled keys of committed blocks.
// Oracle = committed tokens appended one at a time through the same real entry point.
// Build & run (from repo root):
//   nvcc -std=c++17 -O3 -arch=sm_86 --expt-relaxed-constexpr -Isrc tests/test_qsa_indexer_rollback.cu src/kernels_gdn_qsa.cu src/kernels_sm86_dense.cu -o /tmp/test_qsa_indexer_rollback && /tmp/test_qsa_indexer_rollback
#include "kernels_gdn_qsa.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace leanlab;

#define CK(e) do { cudaError_t r = (e); if (r != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(r), __LINE__); exit(1); } } while (0)

constexpr int IN = 2048, NPOS = 256, BLKS = NPOS / Q4_IDX_BLOCK;
constexpr int TAIL_ROWS = 64; // >= any ring size the kernel may use
constexpr size_t TAIL_B = (size_t)TAIL_ROWS * Q4_IDX_DIM * sizeof(float);
constexpr size_t POOL_B = (size_t)BLKS * Q4_IDX_DIM * sizeof(float);

static std::mt19937 rng(7);

static float *dalloc(size_t bytes) { float *p = nullptr; CK(cudaMalloc(&p, bytes)); return p; }

static std::vector<float> randf(size_t n) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto &x : v) x = u(rng);
    return v;
}

static DevTensor w_ik;
static float *d_gamma, *d_tail, *d_pooled, *d_x, *d_scores;
static std::vector<float> committed; // [NPOS, IN]

static void append(const float *rows, int pos0, int T) {
    CK(cudaMemcpy(d_x, rows, (size_t)T * IN * sizeof(float), cudaMemcpyHostToDevice));
    qsa_indexer_append_only(d_x, w_ik, d_gamma, d_pooled, d_tail, d_scores, pos0, T, 0);
    CK(cudaGetLastError());
}

static void reset() {
    CK(cudaMemset(d_tail, 0, TAIL_B));
    CK(cudaMemset(d_pooled, 0, POOL_B));
}

static void append_committed(int from, int to) {
    for (int p = from; p < to; ++p) append(&committed[(size_t)p * IN], p, 1);
}

// One verify window: `acc` committed rows followed by T - acc rejected junk rows.
static void speculate(int pos0, int T, int acc) {
    std::vector<float> w = randf((size_t)T * IN);
    memcpy(w.data(), &committed[(size_t)pos0 * IN], (size_t)acc * IN * sizeof(float));
    append(w.data(), pos0, T);
}

static std::vector<float> pooled() {
    std::vector<float> h(BLKS * Q4_IDX_DIM);
    CK(cudaMemcpy(h.data(), d_pooled, POOL_B, cudaMemcpyDeviceToHost));
    return h;
}

int main() {
    std::vector<uint8_t> wq((size_t)Q4_IDX_DIM * (IN / 32) * 34);
    for (size_t b = 0; b < wq.size(); b += 34) {
        const uint16_t s = 0x1000 + rng() % 0x0c00; // small positive fp16 scale
        memcpy(&wq[b], &s, 2);
        for (int i = 2; i < 34; ++i) wq[b + i] = (uint8_t)rng();
    }
    void *d_w = nullptr;
    CK(cudaMalloc(&d_w, wq.size()));
    CK(cudaMemcpy(d_w, wq.data(), wq.size(), cudaMemcpyHostToDevice));
    w_ik = {d_w, QT_Q8_0, IN, Q4_IDX_DIM};

    const std::vector<float> gamma(Q4_IDX_DIM, 1.0f);
    d_gamma = dalloc(Q4_IDX_DIM * sizeof(float));
    CK(cudaMemcpy(d_gamma, gamma.data(), Q4_IDX_DIM * sizeof(float), cudaMemcpyHostToDevice));
    d_tail = dalloc(TAIL_B);
    d_pooled = dalloc(POOL_B);
    d_x = dalloc((size_t)Q4_MAX_VERIFY_T * IN * sizeof(float));
    d_scores = dalloc((size_t)Q4_MAX_VERIFY_T * Q4_IDX_DIM * sizeof(float));
    committed = randf((size_t)NPOS * IN);

    reset();
    append_committed(0, NPOS);
    const std::vector<float> ref = pooled();

    int pass = 0, fail = 0;
    auto check = [&](int end, const char *what, int T, int pos0, int acc) {
        const std::vector<float> got = pooled();
        const size_t n = (size_t)(end / Q4_IDX_BLOCK) * Q4_IDX_DIM * sizeof(float);
        if (memcmp(got.data(), ref.data(), n) == 0) { ++pass; return; }
        if (++fail <= 10) printf("FAIL %s T=%d pos0=%d (%%4=%d) acc=%d\n", what, T, pos0, pos0 % 4, acc);
    };

    const int Ts[] = {2, 3, 4, 5, 6, 8, 12};
    for (int T : Ts)
        for (int r = 0; r < Q4_IDX_BLOCK; ++r)
            for (int acc = 1; acc <= T; ++acc) {
                const int pos0 = 20 + r; // prefix long enough to wrap the ring
                const int end = (pos0 + T + Q4_IDX_BLOCK - 1) / Q4_IDX_BLOCK * Q4_IDX_BLOCK;
                reset();
                append_committed(0, pos0);
                speculate(pos0, T, acc);
                append_committed(pos0 + acc, end);
                check(end, "single", T, pos0, acc);
            }
    printf("single-window: pass=%d fail=%d\n", pass, fail);
    const int p1 = pass, f1 = fail;

    // Back-to-back speculative windows, each starting at the previous accept point.
    for (int seq = 0; seq < 100; ++seq) {
        reset();
        int pos = 0;
        while (pos + Q4_MAX_VERIFY_T <= NPOS - Q4_IDX_BLOCK) {
            const int T = Ts[rng() % 7];
            const int acc = 1 + (int)(rng() % T);
            speculate(pos, T, acc);
            pos += acc;
        }
        const int end = (pos + Q4_IDX_BLOCK - 1) / Q4_IDX_BLOCK * Q4_IDX_BLOCK;
        append_committed(pos, end);
        check(end, "chain", 0, seq, 0);
    }
    printf("chained-window: pass=%d fail=%d\n", pass - p1, fail - f1);

    // The engine commits q4_ix_pooled_bytes(n) for n positions: the last blocks must land inside it, next to its end.
    for (int ctx : {8192, 32768, 131072}) {
        const size_t bytes = q4_ix_pooled_bytes(ctx), guard = 64 << 10;
        float *real = d_pooled;
        d_pooled = dalloc(bytes + guard);
        CK(cudaMemset(d_pooled, 0xff, bytes + guard));
        for (int p = ctx - Q4_IDX_TAIL_RING; p < ctx; ++p) append(&committed[(size_t)(p % NPOS) * IN], p, 1);
        std::vector<uint8_t> h(Q4_IDX_DIM * sizeof(float) + guard);
        CK(cudaMemcpy(h.data(), (uint8_t *)d_pooled + bytes - Q4_IDX_DIM * sizeof(float), h.size(), cudaMemcpyDeviceToHost));
        const auto ff = [](uint8_t b) { return b == 0xff; };
        const auto end = h.begin() + Q4_IDX_DIM * sizeof(float);
        const bool ok = !std::all_of(h.begin(), end, ff) && std::all_of(end, h.end(), ff);
        ok ? ++pass : ++fail;
        printf("pooled arena ctx=%d: %zu bytes, last block inside %s\n", ctx, bytes, ok ? "ok" : "FAIL");
        CK(cudaFree(d_pooled));
        d_pooled = real;
    }
    printf("TOTAL pass=%d fail=%d\n", pass, fail);
    return fail ? 1 : 0;
}
