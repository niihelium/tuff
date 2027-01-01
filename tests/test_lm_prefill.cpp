// Layer-major prefill must leave the same model state as chunked prefill: teacher-forces one continuation after
// each mode and compares full logits. Three more chunked runs give the noise floor (CPU and GPU expert kernels differ
// slightly, so results depend on which experts are cached); single repeats vary several-fold. Those four use the original prefill kernels; the modes
// after them use the fast ones (TUFF_PF_*), so they are checked too.
// Needs a model pack and GPU. Build & run (from repo root, after building tuff; add -I/-L for your CUDA toolkit if needed):
//   g++ -std=gnu++20 -O2 -Isrc tests/test_lm_prefill.cpp build/libtuff_core.a -lcudart -lcuda -lpthread -o /tmp/test_lm_prefill && /tmp/test_lm_prefill PACK_DIR SHARD1_GGUF PLE_GGUF PROMPTS
// PROMPTS has one "name|id,id,..." line per prompt. A 2,100-token prompt made from them is always added: with S=1024
// its chunks are 1024 and 1076, so the joined tail is the longest one.
// Also run with PF_CHUNK=2 and a prompt of more than 512 tokens: a MoE batch then holds fewer pairs than one tile, and
// the engine reports an error if a task does not fit. The 2,100-token prompt is skipped there to keep it quick.
#include "engine.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

using namespace leanlab;

int main(int argc, char **argv) {
    if (argc != 5) return 1;
    constexpr int STEPS = 32;
    EngineConfig cfg;
    cfg.pack_dir = argv[1];
    cfg.shard1_gguf = argv[2];
    cfg.ple_gguf = argv[3];
    if (const char *c = getenv("PF_CHUNK")) cfg.pf_chunk = atoi(c);
    use_pack_profile(cfg);
    LeanLabEngine eng;
    if (!eng.init(cfg)) return 1;

    struct Mode { const char *name, *lm, *super, *fast, *early = "0", *ring = "96", *cpu = "0"; };
    const Mode modes[] = {{"chunked", "0", "4096", "0"}, {"chunked again", "0", "4096", "0"},
                          {"chunked again", "0", "4096", "0"}, {"chunked again", "0", "4096", "0"},
                          {"chunked fast", "0", "4096", "1"},
                          {"layer-major", "1", "4096", "1"}, {"layer-major S=1024", "1", "1024", "1"},
                          {"early DMA", "1", "4096", "1", "1"}, {"early DMA S=1024", "1", "1024", "1", "1"},
                          {"early DMA ring=16", "1", "4096", "1", "1", "16"}, // the ring wraps many times per layer
                          {"CPU share", "1", "4096", "1", "1", "96", "1"}, {"CPU share S=1024", "1", "1024", "1", "1", "96", "1"},
                          {"CPU share, late DMA", "1", "4096", "1", "0", "32", "1"}};
    setenv("TUFF_PF_CPU_MAX_PROMPT", "8192", 1); // cover the joined tail of the 2,100-token prompt too
    std::ifstream in(argv[4]);
    std::vector<std::string> lines;
    std::string line, all;
    while (std::getline(in, line)) {
        lines.push_back(line);
        all += line.substr(line.find('|') + 1) + ",";
    }
    if (all.size() < 2) return 1;
    std::string tail = "tail-join|";
    for (size_t i = 0, k = 0; k < 2100; ++i) {
        const char c = all[i % all.size()];
        tail += c;
        k += c == ',';
    }
    if (cfg.pf_chunk >= 4) lines.push_back(tail);
    bool pass = true;
    for (const std::string &line : lines) {
        std::vector<int32_t> prompt;
        std::stringstream ids(line.substr(line.find('|') + 1));
        for (std::string id; std::getline(ids, id, ',');) prompt.push_back(atoi(id.c_str()));
        const int n = (int)prompt.size();
        std::vector<int32_t> forced;
        std::vector<float> ref, logits(Q4_VOCAB);
        double noise = 0.0;
        for (const Mode &m : modes) {
            setenv("TUFF_LM_PREFILL", m.lm, 1);
            setenv("TUFF_LM_SUPER_CHUNK", m.super, 1);
            setenv("TUFF_LM_EARLY_DMA", m.early, 1);
            setenv("TUFF_PF_CPU_SHARE", m.cpu, 1);
            setenv("TUFF_LM_RING_SLOTS", m.early[0] == '1' ? m.ring : "32", 1);
            for (const char *f : {"TUFF_PF_DENSE_FAST", "TUFF_PF_MOE_BIGTILE", "TUFF_PF_QSA_FAST", "TUFF_PF_GDN_FAST"}) setenv(f, m.fast, 1);
            eng.reset();
            const auto t0 = std::chrono::steady_clock::now();
            const int32_t first = eng.prefill(prompt.data(), n, 0);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const bool is_ref = ref.empty();
            if (is_ref) forced.push_back(first);
            double kl_sum = 0.0, kl_max = 0.0;
            int same = first == forced[0];
            for (int t = 0; t < STEPS; ++t) {
                int32_t am = 0;
                if (!eng.forward_verify(&forced[t], 1, n + t, &am, logits.data())) return 1;
                eng.commit_verify(1, n + t, &forced[t]);
                am = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
                double z = 0.0;
                const float top = logits[am];
                for (float v : logits) z += std::exp((double)(v - top));
                for (float &v : logits) v = (float)((double)(v - top) - std::log(z));
                if (is_ref) {
                    forced.push_back(am);
                    ref.insert(ref.end(), logits.begin(), logits.end());
                    continue;
                }
                same += am == forced[t + 1];
                double kl = 0.0;
                const float *p = ref.data() + (size_t)t * Q4_VOCAB;
                for (int v = 0; v < Q4_VOCAB; ++v) kl += std::exp((double)p[v]) * (p[v] - logits[v]);
                kl_sum += kl;
                kl_max = std::max(kl_max, kl);
            }
            if (eng.has_cuda_error() || eng.verify_failed()) return 1;
            const double kl_mean = kl_sum / STEPS;
            if (&m >= &modes[1] && &m <= &modes[3]) noise = std::max(noise, kl_mean);
            const bool ok = is_ref || (std::isfinite(kl_mean) && kl_mean < std::max(0.01, 4.0 * noise));
            pass = pass && ok;
            printf("%-10s n=%d %-19s %7.1f tok/s", line.substr(0, line.find('|')).c_str(), n, m.name, n / s);
            if (!is_ref) printf("  top1 %d/%d  KL mean %.2e max %.2e%s", same, STEPS + 1, kl_mean, kl_max, ok ? "" : "  FAIL");
            printf("\n");
            fflush(stdout);
        }
    }
    printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
