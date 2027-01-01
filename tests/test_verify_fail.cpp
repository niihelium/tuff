// A verify that cannot run must emit nothing, set verify_failed(), and leave the engine usable after reset().
// Needs a model pack and GPU. Build & run (from repo root, after building tuff; add -I/-L for your CUDA toolkit if needed):
//   g++ -std=gnu++20 -O2 -Isrc tests/test_verify_fail.cpp build/libtuff_core.a -lcudart -lcuda -lpthread -o /tmp/test_verify_fail && /tmp/test_verify_fail PACK_DIR SHARD1_GGUF PLE_GGUF
#include "engine.hpp"
#include <algorithm>
#include <cstdlib>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); exit(1); } } while (0)

int main(int argc, char **argv) {
    CHECK(argc == 4);
    leanlab::EngineConfig cfg;
    cfg.pack_dir = argv[1];
    cfg.shard1_gguf = argv[2];
    cfg.ple_gguf = argv[3];
    cfg.max_ctx = 128;
    cfg.admit_max = 0;
    leanlab::LeanLabEngine eng;
    CHECK(eng.init(cfg));

    const int32_t prompt[] = {7734, 264, 4101, 12654, 709, 310, 12204, 76938};
    int32_t out[leanlab::Q4_MAX_VERIFY_T];
    std::vector<float> logits((size_t)leanlab::Q4_MAX_VERIFY_T * leanlab::Q4_VOCAB);
    auto greedy = [](int, float *row, int32_t, int *) {
        return (int32_t)(std::max_element(row, row + leanlab::Q4_VOCAB) - row);
    };
    const int32_t first = eng.prefill(prompt, 8, 0);
    const int k = eng.spec_step(first, 8, out);
    CHECK(k >= 1 && !eng.verify_failed());
    const int32_t second = out[0];

    CHECK(eng.spec_step(first, cfg.max_ctx - 1, out) == 0 && eng.verify_failed());
    eng.reset();
    CHECK(!eng.verify_failed());
    CHECK(eng.spec_step_sampled(first, cfg.max_ctx - 1, out, logits.data(), greedy) == 0 && eng.verify_failed());
    eng.reset();
    CHECK(eng.prefill(std::vector<int32_t>(200, 264).data(), 200, 0) == 0 && eng.verify_failed());

    eng.reset();
    CHECK(eng.prefill(prompt, 8, 0) == first && eng.spec_step(first, 8, out) >= 1 && out[0] == second);
    CHECK(!eng.verify_failed() && !eng.has_cuda_error());
    puts("OK");
}
