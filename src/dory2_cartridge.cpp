#include "dory2_cartridge.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <immintrin.h>

namespace leanlab {
namespace {

// Lower-case words; bytes >= 0x80 count as letters, so UTF-8 names stay whole.
std::vector<std::string> words(const std::string &s) {
    std::vector<std::string> out(1);
    for (unsigned char c : s) {
        if (c >= 'A' && c <= 'Z') c += 32;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c >= 0x80) out.back() += (char)c;
        else if (!out.back().empty()) out.emplace_back();
    }
    if (out.back().empty()) out.pop_back();
    return out;
}

} // namespace

int d2_tag_id(const std::string &tag) {
    if (tag == "h_in") return 100;
    int a = -1, b = -1, n = 0;
    auto whole = [&] { return n == (int)tag.size(); };
    const char *t = tag.c_str();
    if (sscanf(t, "in_%d%n", &a, &n) == 1 && whole() && a >= 0 && a < D2_N_INPUT) return a;
    if (sscanf(t, "s%d%n", &a, &n) == 1 && whole() && a >= 0 && a < D2_MAX_LOOPS) return 200 + a;
    if (sscanf(t, "out_%d%n", &a, &n) == 1 && whole() && a >= D2_N_INPUT + D2_N_RECURRENT && a < D2_N_LAYERS) return 1000 + a;
    if (sscanf(t, "l%d_%d%n", &a, &b, &n) == 2 && whole() && a >= 0 && a < D2_MAX_LOOPS && b >= D2_N_INPUT &&
        b < D2_N_INPUT + D2_N_RECURRENT) return 1000 * (2 + a) + b;
    return -1;
}

bool Dory2Cartridge::load(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const auto size = f ? (uint64_t)f.tellg() : 0;
    Dory2CartHeader h{};
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(&h), sizeof(h)) || h.magic != D2C_MAGIC || h.version != 1 ||
        size != sizeof(h) + (uint64_t)h.n_entries * sizeof(Dory2CartEntry)) {
        fprintf(stderr, "[dory2] not a valid .d2c cartridge: %s\n", path.c_str());
        return false;
    }
    entries_.resize(h.n_entries);
    if (h.n_entries && !f.read(reinterpret_cast<char *>(entries_.data()), size - sizeof(h))) return false;
    by_entity_.clear();
    max_words_ = 0;
    for (uint32_t i = 0; i < h.n_entries; ++i) {
        const Dory2CartEntry &e = entries_[i];
        // chains only point forward, so following one always ends
        if (e.entry_id != i || e.target_tid >= D2_VOCAB || e.chain_next_id >= (int64_t)h.n_entries ||
            (e.chain_next_id != -1 && e.chain_next_id <= (int64_t)i) || !std::isfinite(e.default_scale) ||
            !memchr(e.entity_utf8, 0, sizeof(e.entity_utf8))) {
            fprintf(stderr, "[dory2] cartridge entry %u is invalid\n", i);
            return false;
        }
        const auto w = words(e.entity_utf8);
        if (w.empty()) continue;
        std::string key = w[0];
        for (size_t j = 1; j < w.size(); ++j) key += " " + w[j];
        by_entity_[key].push_back((int)i);
        max_words_ = std::max(max_words_, w.size());
    }
    return true;
}

int Dory2Cartridge::route(const std::string &text, const float *query, float threshold) const {
    const auto w = words(text);
    int best = -1;
    float best_score = -INFINITY;
    for (size_t i = 0; i < w.size(); ++i) {
        std::string key;
        for (size_t n = 1; n <= max_words_ && i + n <= w.size(); ++n) {
            key += (n > 1 ? " " : "") + w[i + n - 1];
            const auto it = by_entity_.find(key);
            if (it == by_entity_.end()) continue;
            for (int id : it->second) {
                float score = (float)key.size();
                if (query) {
                    score = 0.0f;
                    for (int d = 0; d < D2C_KEY_DIM; ++d) score += query[d] * _cvtsh_ss(entries_[id].key_f16[d]);
                    if (score < threshold) continue;
                }
                if (score > best_score) { best_score = score; best = id; }
            }
        }
    }
    return best;
}

} // namespace leanlab
