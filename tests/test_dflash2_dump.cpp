// Runs the DFlash-2 drafter on random taps and dumps its inputs and results for tests/test_dflash2.py, which builds and runs this.
#include "dflash2_drafter.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
using namespace leanlab;
using D = DFlash2Drafter;

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const std::string pack = argv[1], dir = argv[3];
    const char *vocab = argc > 4 ? argv[4] : "";
    std::ifstream f(std::string(argv[2]) + "/dense.q4p", std::ios::binary);
    DenseHeader hdr{};
    f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    std::vector<TensorDesc> td(hdr.n_tensors);
    f.read(reinterpret_cast<char *>(td.data()), (std::streamsize)(td.size() * sizeof(TensorDesc)));
    DevTensor head{};
    std::vector<uint8_t> head_host;
    for (const TensorDesc &t : td) {
        if (strcmp(t.name, "output.weight") != 0) continue;
        head_host.resize(t.size_bytes);
        f.seekg((std::streamoff)(hdr.data_offset + t.offset));
        f.read(reinterpret_cast<char *>(head_host.data()), (std::streamsize)t.size_bytes);
        void *p = nullptr;
        if (cudaMalloc(&p, t.size_bytes) != cudaSuccess) return 2;
        cudaMemcpy(p, head_host.data(), t.size_bytes, cudaMemcpyHostToDevice);
        head = {p, t.qtype, (int)t.dims[0], (int)t.dims[1]};
    }
    if (!head.dev) { fprintf(stderr, "no output.weight\n"); return 2; }
    cudaStream_t s;
    cudaStreamCreate(&s);
    float *d_logits = nullptr, *d_x = nullptr;
    void *tap_buf = nullptr;
    constexpr int MAXN = 2600;
    cudaMalloc(&d_logits, (size_t)D::kDrafts * Q4_VOCAB * 4);
    cudaMalloc(&d_x, (size_t)MAXN * Q4_N_EMBD * 4);
    cudaMalloc(&tap_buf, D::tap_bytes(MAXN));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    auto randn = [&](size_t n, float a) { std::vector<float> v(n); for (float &x : v) x = nd(rng) * a; return v; };
    auto save = [&](const std::string &name, const void *p, size_t bytes) {
        std::ofstream(dir + "/" + name, std::ios::binary).write(static_cast<const char *>(p), (std::streamsize)bytes);
    };
    const auto mask = randn(Q4_N_EMBD, 0.02f), anchor_emb = randn(Q4_N_EMBD, 0.02f);
    save("mask", mask.data(), mask.size() * 4);
    save("anchor", anchor_emb.data(), anchor_emb.size() * 4);
    D dr;
    if (!dr.init(pack.c_str(), head, head_host.data(), vocab, 96000, mask.data(), d_logits, true, s)) return 1;

    // Case = list of context updates, then a draft: short context, more than the window in uneven updates, and a rewind.
    struct Case { const char *name; std::vector<std::pair<int, int>> ctx; }; // {pos0, n}
    const std::vector<Case> cases = {{"short", {{0, 5}, {5, 12}}}, {"wrap", {{0, 2600}, {2600, 7}, {2607, 1}}}, {"rewind", {{0, 300}, {290, 40}}}};
    for (const Case &c : cases) {
        dr.reset();
        int pos = 0, k = 0;
        for (auto [pos0, n] : c.ctx) {
            const D::Taps taps = D::Taps::at(tap_buf, n);
            std::vector<float> all((size_t)n * D::kTapWidth);
            for (int t = 0; t < D::kTaps; ++t) {
                const auto x = randn((size_t)n * Q4_N_EMBD, 1.0f + t);
                for (int r = 0; r < n; ++r) memcpy(&all[(size_t)r * D::kTapWidth + t * Q4_N_EMBD], &x[(size_t)r * Q4_N_EMBD], Q4_N_EMBD * 4);
                cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
                D::tap(d_x, t, n, taps, s);
                cudaStreamSynchronize(s);
            }
            save(std::string(c.name) + ".ctx" + std::to_string(k++) + "." + std::to_string(pos0), all.data(), all.size() * 4);
            dr.context(taps, n, pos0, s);
            pos = pos0 + n;
        }
        int32_t tok[D::kDrafts];
        float prob[D::kDrafts];
        if (!dr.draft(anchor_emb.data(), 1234, pos, tok, prob, s)) return 1;
        std::vector<float> fn((size_t)D::kRows * Q4_N_EMBD);
        cudaMemcpy(fn.data(), dr.final_rows(), fn.size() * 4, cudaMemcpyDeviceToHost);
        save(std::string(c.name) + ".fn", fn.data(), fn.size() * 4);
        save(std::string(c.name) + ".tok", tok, sizeof(tok));
        save(std::string(c.name) + ".prob", prob, sizeof(prob));
        cudaStreamSynchronize(s);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 300; ++i) dr.draft(anchor_emb.data(), 1234, pos, tok, prob, s);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 300;
        printf("%s: pos %d, %.3f ms/draft\n", c.name, pos, ms);
        const D::Taps taps = D::Taps::at(tap_buf, MAXN);
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < 300; ++i) { dr.context(taps, 4, pos, s); cudaStreamSynchronize(s); }
        printf("%s: context of 4 rows %.3f ms\n", c.name, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / 300);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); return 1; }
    return 0;
}
