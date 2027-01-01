// STRP profile round trip: record_routes -> save_profile -> byte check -> ExpertCache::init preload.
// Uses synthetic experts and 64 MiB of VRAM; no model pack needed.
// Build & run (from repo root, after building tuff; add -I/-L for your CUDA toolkit if needed):
//   g++ -std=gnu++20 -O2 -Isrc tests/test_expert_profile.cpp build/libtuff_core.a -lcudart -lcuda -lpthread -o /tmp/test_expert_profile && /tmp/test_expert_profile
#include "expert_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace leanlab;

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); exit(1); } } while (0)

int main() {
    constexpr uint32_t L = 40, E = 256, N = L * E;
    constexpr size_t SLOT = 16384;
    ExpertsGPUHeader hdr{};
    for (uint32_t l = 0; l < L; ++l) {
        hdr.layers[l].slot_bytes = SLOT;
        hdr.layers[l].file_offset = (uint64_t)l * E * SLOT;
    }
    std::vector<uint8_t> pack(N * SLOT);
    const char *path = "/tmp/test_expert_profile.bin";

    // Count depends on (l, e) with many ties; the MTP layer and bad ids must be ignored.
    auto count_of = [](uint32_t l, uint32_t e) { return (l * 31 + e * 17) % 23; };
    ExpertCache rec;
    CHECK(rec.init(hdr, pack.data(), 64u << 20, nullptr, nullptr, false));
    for (uint32_t l = 0; l < L; ++l)
        for (uint32_t e = 0; e < E; ++e) {
            std::vector<int> ids(count_of(l, e), (int)e);
            rec.record_routes((int)l, ids.data(), (int)ids.size());
        }
    const int bad[] = {-1, 256}, ok[] = {0};
    rec.record_routes(0, bad, 2);
    rec.record_routes(Q4_MTP_LAYER, ok, 1);
    rec.reset_stats(); // must keep the route counts
    CHECK(rec.save_profile(path));
    CHECK(!rec.save_profile("/nonexistent-dir/p.bin"));
    rec.shutdown();

    std::vector<uint8_t> raw(81945);
    FILE *fp = fopen(path, "rb");
    CHECK(fp);
    CHECK(fread(raw.data(), 1, raw.size(), fp) == 81944);
    fclose(fp);
    uint32_t h[6];
    memcpy(h, raw.data(), 24);
    CHECK(memcmp(raw.data(), "STRP", 4) == 0);
    CHECK(h[1] == 1 && h[2] == L && h[3] == E && h[4] == N && h[5] == N);
    std::vector<uint16_t> pairs(2 * N);
    std::vector<uint32_t> inv(N);
    memcpy(pairs.data(), raw.data() + 24, 4 * N);
    memcpy(inv.data(), raw.data() + 24 + 4 * N, 4 * N);
    uint32_t prev_key = 0, prev_cnt = ~0u;
    for (uint32_t r = 0; r < N; ++r) {
        const uint32_t l = pairs[2 * r], e = pairs[2 * r + 1], key = l * E + e;
        CHECK(l < L && e < E && inv[key] == r);
        const uint32_t c = count_of(l, e);
        CHECK(c < prev_cnt || (c == prev_cnt && key > prev_key));
        prev_key = key;
        prev_cnt = c;
    }

    // The real reader must preload exactly the hottest prefix.
    ExpertCache use;
    CHECK(use.init(hdr, pack.data(), 64u << 20, path, nullptr, false));
    const uint32_t slots = (uint32_t)use.total_slots();
    CHECK(slots > 0 && slots < N);
    for (uint32_t r = 0; r < N; ++r)
        CHECK((use.lookup_slot(pairs[2 * r], pairs[2 * r + 1], false) >= 0) == (r < slots));
    // A profile of another geometry is ignored: slots fall back to experts 0..k of every layer.
    h[3] = 128;
    memcpy(raw.data(), h, 24);
    CHECK((fp = fopen(path, "wb")) && fwrite(raw.data(), 1, 81944, fp) == 81944 && fclose(fp) == 0);
    CHECK(use.init(hdr, pack.data(), 64u << 20, path, nullptr, false));
    for (uint32_t l = 0; l < L; ++l) CHECK(use.lookup_slot((int)l, 0, false) >= 0);
    remove(path);

    // TUFF_MTP_SLOT_QUOTA reserves slots for the unpinned MTP layer next to a trunk-only profile.
    hdr.layers[Q4_MTP_LAYER].slot_bytes = SLOT;
    hdr.layers[Q4_MTP_LAYER].file_offset = 0;
    CHECK(rec.init(hdr, pack.data(), 64u << 20, nullptr, nullptr, false));
    rec.record_routes(0, ok, 1);
    CHECK(rec.save_profile(path));
    for (int quota : {0, 32}) {
        setenv("TUFF_MTP_SLOT_QUOTA", quota ? "32" : "0", 1);
        CHECK(use.init(hdr, pack.data(), 64u << 20, path, nullptr, false));
        int n = 0;
        for (uint32_t e = 0; e < E; ++e) n += use.lookup_slot(Q4_MTP_LAYER, (int)e, false) >= 0;
        CHECK(n == (quota ? quota : 1));
    }
    remove(path);
    printf("OK: %u pairs, %u hottest preloaded\n", N, slots);
}
