// Prefill unpack-once kernels (dot_tile) vs the 1xT kernels: bitwise comparison of float outputs.
// Build & run (from repo root; the pack argument adds real expert rows):
//   g++ -std=gnu++20 -O3 -march=znver3 -Wno-subobject-linkage -Isrc tests/test_cpu_miss_pf.cpp -o /tmp/test_cpu_miss_pf -lpthread && /tmp/test_cpu_miss_pf [experts_cpu.q4p]
#include "cpu_miss_pool.cpp"

#include <random>

using namespace leanlab;

static std::mt19937 rng(7);
static long n_cmp = 0, n_bad = 0;

static void check(uint32_t qt, int n, const uint8_t *rows, const char *what) {
    const size_t rb = q4_ggml_row_bytes(qt, n);
    const int nb = n / kQK_K;
    for (int nt : {1, 2, 3, 4, 5, 6, 7, 8, 9, 64, 256}) {
        std::vector<block_q8_K> y(static_cast<size_t>(nt) * nb);
        std::vector<Q80Act> y0(nt);
        std::vector<int> tok(nt);
        for (int t = 0; t < nt; ++t) tok[t] = nt - 1 - t;
        for (auto &b : y) {
            b.d = std::uniform_real_distribution<float>(1e-4f, 0.1f)(rng);
            for (auto &q : b.qs) q = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127); // q8_K never emits -128
            for (int j = 0; j < kQK_K / 16; ++j) {
                int sum = 0;
                for (int k = 0; k < 16; ++k) sum += b.qs[j * 16 + k];
                b.bsums[j] = static_cast<int16_t>(sum);
            }
        }
        std::vector<float> x(Q4_N_EMBD);
        for (int t = 0; t < nt; ++t) {
            for (auto &v : x) v = std::normal_distribution<float>()(rng);
            quantize_row_q8_0(x.data(), &y0[t], n);
        }
        for (int nr = 1; nr <= kPfRows; ++nr) {
            for (const int *idx : {static_cast<const int *>(nullptr), static_cast<const int *>(tok.data())}) {
                std::vector<float> got(static_cast<size_t>(nr) * nt), ref(got.size());
                dot_tile(qt, n, rows, rb, nr, y.data(), y0.data(), idx, nt, got.data(), nt);
                for (int r = 0; r < nr; ++r) {
                    for (int t = 0; t < nt; ++t) {
                        const int s = idx ? idx[t] : t;
                        const block_q8_K *yk[1] = {y.data() + static_cast<size_t>(s) * nb};
                        const Q80Act *yq[1] = {&y0[s]};
                        dot_row_dispatch(qt, n, rows + r * rb, yk, yq, 1, &ref[static_cast<size_t>(r) * nt + t]);
                    }
                }
                ++n_cmp;
                if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) {
                    if (n_bad++ < 10) printf("MISMATCH %s qt=%u n=%d nt=%d nr=%d indexed=%d\n", what, qt, n, nt, nr, idx != nullptr);
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    for (uint32_t qt : {QT_Q3_K, QT_Q2_K, QT_Q2_0, QT_Q4_K, QT_Q5_K}) {
        for (int n : {Q4_N_EMBD, Q4_INTER}) {
            for (int it = 0; it < 8; ++it) {
                const size_t rb = q4_ggml_row_bytes(qt, n);
                std::vector<uint8_t> rows(rb * kPfRows);
                for (auto &b : rows) b = static_cast<uint8_t>(rng());
                // random bytes can put NaN/inf in the fp16 block scales: overwrite them
                const size_t bs = rb / (n / (qt == QT_Q2_0 ? kQK2_0 : kQK_K));
                for (size_t off = 0; off < rows.size(); off += bs) {
                    const uint16_t d = fp32_to_fp16(std::uniform_real_distribution<float>(1e-3f, 1.0f)(rng));
                    const size_t at = qt == QT_Q3_K ? offsetof(block_q3_K, d) : qt == QT_Q2_K ? offsetof(block_q2_K, d) : 0;
                    std::memcpy(&rows[off + at], &d, 2);
                    if (qt == QT_Q2_K) std::memcpy(&rows[off + offsetof(block_q2_K, dmin)], &d, 2);
                    if (qt == QT_Q4_K || qt == QT_Q5_K) std::memcpy(&rows[off + 2], &d, 2);
                }
                check(qt, n, rows.data(), "random");
            }
        }
    }
    if (argc > 1) {
        FILE *f = std::fopen(argv[1], "rb");
        ExpertsCPUHeader h{};
        if (!f || std::fread(&h, sizeof(h), 1, f) != 1) { printf("cannot read %s\n", argv[1]); return 1; }
        CpuMissPool pool;
        if (!pool.init(argv[1])) return 1;
        for (int n : {1, 7, 5000}) { // parallel_for runs every index exactly once
            std::vector<std::atomic<int>> seen(n);
            pool.parallel_for(n, [&](int i) { seen[i]++; });
            for (auto &c : seen) if (c != 1) { printf("FAIL parallel_for n=%d\n", n); return 1; }
        }
        long real[16] = {};
        for (uint32_t il = 0; il < h.n_layers; ++il) {
            const LayerExpDescCPU &d = h.layers[il];
            const struct { uint32_t qt; int n; uint64_t off; } part[3] = {
                {d.gate_qtype, Q4_N_EMBD, 0},
                {d.up_qtype, Q4_N_EMBD, d.gate_bytes},
                {d.down_qtype, Q4_INTER, d.gate_bytes + d.up_bytes}};
            for (const auto &p : part) {
                std::vector<uint8_t> rows(q4_ggml_row_bytes(p.qt, p.n) * kPfRows);
                std::fseek(f, static_cast<long>(d.file_offset + (rng() % h.n_experts) * d.expert_stride + p.off), SEEK_SET);
                if (std::fread(rows.data(), 1, rows.size(), f) != rows.size()) { printf("short read\n"); return 1; }
                check(p.qt, p.n, rows.data(), "real");
                ++real[p.qt & 15];
            }
        }
        std::fclose(f);
        for (int q = 0; q < 16; ++q) if (real[q]) printf("real row sets: qt=%d x%ld\n", q, real[q]);
    }
    printf("%ld comparisons, %ld mismatches\n", n_cmp, n_bad);
    return n_bad != 0;
}
