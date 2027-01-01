// STRP profile round trip: record_routes -> save_profile -> byte check -> ExpertCache::init preload.
// Then the layer-major prefill cache cycle: lend the tail, take it back, refill, replace a resident.
// Uses synthetic experts and 64 MiB of VRAM; no model pack needed.
// Build & run (from repo root, after building tuff; add -I/-L for your CUDA toolkit if needed):
//   g++ -std=gnu++20 -O2 -Isrc tests/test_expert_profile.cpp build/libtuff_core.a -lcudart -lcuda -lpthread -o /tmp/test_expert_profile && /tmp/test_expert_profile
#include "expert_cache.hpp"

#include <cuda_runtime.h>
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

    // Lend 16 MiB, take it back: every slot must be resident again, most-used absent experts first,
    // and each resident expert's device bytes must equal its host blob.
    for (uint32_t k = 0; k < N; ++k) memcpy(&pack[(size_t)k * SLOT], &k, 4);
    hdr.layers[Q4_MTP_LAYER] = {};
    CacheSpec spec = qwen4_cache_spec();
    spec.reserve_mib = 0;
    CHECK(use.init(hdr, pack.data(), 64u << 20, nullptr, nullptr, false, spec));
    const int full = use.total_slots();
    CHECK(use.release_tail_bytes(16u << 20, nullptr, nullptr) == 16u << 20 && use.total_slots() < full);
    const size_t free_b = vmm_query_free_vram();
    CHECK(use.reclaim_tail_bytes(nullptr, nullptr, free_b - (16u << 20)) == 16u << 20 && use.total_slots() == full);
    std::vector<uint32_t> uses((size_t)Q4_TOTAL_LAYERS * E, 0);
    uses[5 * E + 250] = 7;
    CHECK(!use.resident(5, 250));
    CHECK(!use.refill_empty_slots(nullptr, nullptr));
    CHECK(use.refill_empty_slots(nullptr, uses.data()));
    CHECK(use.resident(5, 250) && use.resident(6, 0) && !use.resident(6, 255));
    // Out of range, absent victim, expert already resident: refused without a change.
    CHECK(!use.replace(-1, 0, 255, 9) && !use.replace(Q4_TOTAL_LAYERS, 0, 255, 9) && !use.replace(6, -1, 255, 9));
    CHECK(!use.replace(6, 0, (int)E, 9) && !use.replace(6, 254, 255, 9) && !use.replace(6, 0, 1, 9) && !use.replace(6, 0, 0, 9));
    CHECK(use.resident(6, 0) && use.resident(6, 1) && !use.resident(6, 255));
    uint8_t *dst = use.replace(6, 0, 255, 9);
    CHECK(dst);
    CHECK(!use.resident(6, 0) && use.resident(6, 255));
    CHECK(cudaMemcpy(dst, use.host_blob(6, 255), SLOT, cudaMemcpyHostToDevice) == cudaSuccess);
    int n_res = 0;
    for (uint32_t k = 0; k < N; ++k) {
        if (!use.resident((int)(k / E), (int)(k % E))) continue;
        uint32_t got = ~0u;
        CHECK(cudaMemcpy(&got, use.lookup_gu((int)(k / E), (int)(k % E)), 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(got == k);
        n_res++;
    }
    CHECK(n_res == full);
    printf("OK: %u pairs, %u hottest preloaded\n", N, slots);
}
