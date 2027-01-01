// TUFF_CPU_POOL_V2=0 vs 1: bitwise comparison of eval_misses on real expert rows, T=1..12; "bench" adds a latency A/B.
// Build & run (from repo root):
//   g++ -std=gnu++20 -O3 -march=znver3 -Isrc tests/test_cpu_pool_v2.cpp src/cpu_miss_pool.cpp -o /tmp/test_cpu_pool_v2 -lpthread && /tmp/test_cpu_pool_v2 experts_cpu.q4p [bench]
#include "cpu_miss_pool.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <random>
#include <set>
#include <thread>
#include <tuple>
#include <vector>

using namespace leanlab;
using clk = std::chrono::steady_clock;

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s experts_cpu.q4p [bench]\n", argv[0]); return 2; }
    ExpertsCPUHeader h{};
    FILE *f = std::fopen(argv[1], "rb");
    if (!f || std::fread(&h, sizeof(h), 1, f) != 1) { printf("cannot read %s\n", argv[1]); return 1; }
    std::fclose(f);

    std::vector<int> layers; // first layer of each gate/up/down type combination
    std::set<std::tuple<uint32_t, uint32_t, uint32_t>> types;
    for (uint32_t i = 0; i < h.n_layers; ++i)
        if (types.insert({h.layers[i].gate_qtype, h.layers[i].up_qtype, h.layers[i].down_qtype}).second) layers.push_back(i);

    std::mt19937 rng(11);
    constexpr int TM = Q4_MAX_VERIFY_T, K = Q4_K_USED;
    std::vector<float> x(TM * Q4_N_EMBD), a(x.size()), b(x.size());
    for (auto &v : x) v = std::normal_distribution<float>()(rng);

    // Same engine placement: worker 0 is the caller on CPU 0. Left unpinned it can share a core with a worker.
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(0, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

    long n_cmp = 0, n_bad = 0;
    for (int threads : {8, 3, 1}) {
        CpuMissPool p[2];
        for (int v : {0, 1}) {
            setenv("TUFF_CPU_POOL_V2", v ? "1" : "0", 1);
            if (!p[v].init(argv[1], threads)) return 1;
        }
        for (int il : layers)
            for (int T = 1; T <= TM; ++T)
                for (int it = 0; it < (threads == 8 ? 6 : 1); ++it) {
                    std::vector<int> id(T * K, -1);
                    std::vector<float> w(T * K, 0.0f);
                    const int pool = it % 2 ? 256 : 6; // 6: experts shared by many tokens
                    for (int t = 0; t < T; ++t)
                        for (int k = 0; k < K; ++k)
                            if (rng() % 8 < 1u + it) {
                                id[t * K + k] = (37 * t * (pool == 256) + k * 5 + static_cast<int>(rng() % 5)) % pool;
                                w[t * K + k] = std::uniform_real_distribution<float>(0.01f, 0.5f)(rng);
                            }
                    if (it == 5) std::this_thread::sleep_for(std::chrono::milliseconds(4)); // workers asleep
                    std::fill(a.begin(), a.end(), 7.0f);
                    std::fill(b.begin(), b.end(), 9.0f);
                    p[0].eval_misses(il, x.data(), T, id.data(), w.data(), a.data());
                    p[1].eval_misses(il, x.data(), T, id.data(), w.data(), b.data());
                    ++n_cmp;
                    if (std::memcmp(a.data(), b.data(), static_cast<size_t>(T) * Q4_N_EMBD * sizeof(float)) != 0 && n_bad++ < 10)
                        printf("MISMATCH layer=%d T=%d it=%d threads=%d\n", il, T, it, threads);
                }
    }
    printf("%zu type combinations, %ld comparisons, %ld mismatches\n", layers.size(), n_cmp, n_bad);
    if (argc < 3 || n_bad) return n_bad != 0;

    CpuMissPool p[2];
    for (int v : {0, 1}) {
        setenv("TUFF_CPU_POOL_V2", v ? "1" : "0", 1);
        if (!p[v].init(argv[1], 8)) return 1;
    }
    for (uint32_t qt : {QT_IQ3_S, QT_IQ4_XS, QT_Q3_K, QT_Q2_K}) {
        int il = -1;
        for (int l : layers) if (h.layers[l].gate_qtype == qt) { il = l; break; }
        if (il < 0) continue;
        volatile uint8_t sink = 0;
        for (const auto &pool : p) // each pool has its own mapping: fault in both, or the second one pays for it
            for (size_t o = 0; o < h.n_experts * h.layers[il].expert_stride; o += 4096) sink = sink + pool.expert_ptr(il, 0)[o];
        printf("gate qt=%u layer %d, T=4, median (p90) us\n", qt, il);
        for (int U : {1, 2, 3, 4, 6, 8, 12}) {
            std::vector<double> us[2];
            int e = 0;
            for (int block = 0; block < 12; ++block) { // 0 1 1 0 0 1 1 0 ...
                const int v = ((block + 1) / 2) % 2;
                std::this_thread::sleep_for(std::chrono::milliseconds(4)); // the other pool stops spinning
                for (int it = 0; it < 41; ++it) {
                    int id[4 * K];
                    float w[4 * K] = {};
                    std::fill(id, id + 4 * K, -1);
                    for (int u = 0; u < U; ++u) { id[(u % 4) * K + u / 4] = (e += 89) % 256; w[(u % 4) * K + u / 4] = 0.1f; }
                    const auto t0 = clk::now();
                    p[v].eval_misses(il, x.data(), 4, id, w, a.data());
                    const auto t1 = clk::now();
                    if (it) us[v].push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                    while (clk::now() < t1 + std::chrono::microseconds(300)) {}
                }
            }
            for (auto &s : us) std::sort(s.begin(), s.end());
            const auto q = [&](int v, double z) { return us[v][static_cast<size_t>(us[v].size() * z)]; };
            printf("  miss=%-2d  v1 %6.1f (%6.1f)  v2 %6.1f (%6.1f)  %+5.1f%%\n", U, q(0, .5), q(0, .9), q(1, .5), q(1, .9),
                   100.0 * (q(1, .5) / q(0, .5) - 1.0));
        }
    }
    return 0;
}
