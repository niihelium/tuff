#pragma once
#include "core/runtime/model_spec.hpp"
#include "pack_format.h"
#include "vmm_arena.cuh"
#include <cstdint>
#include <vector>

namespace leanlab {

// Variable-size ("open_sized") GPU expert cache across all 41 layers (avg ~1.22 MiB/slot
// vs tuff's worst-case 1.94 MiB/slot!). Seeded from expert-profile-real.bin + LFRU eviction.
class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();

    // Reserve a single contiguous VRAM slab of `budget_bytes` (aligned 128B) and carve
    // variable-sized slots per layer according to `hdr.layers[il].slot_bytes`.
    // If `profile_path` exists (Strata STRP expert-profile.bin format), pre-populate
    // hottest pairs and (TUFF_STRP_SCORES=1) seed eviction priority from trailing scores.
    bool init(const ExpertsGPUHeader &hdr,
              const uint8_t *gpu_pack_base,
              size_t budget_bytes,
              const char *profile_path = nullptr,
              void *copy_stream = nullptr,
              bool pin_mtp_layer = true,
              const CacheSpec &spec = qwen4_cache_spec(),
              bool pack_pinned = false); // gpu_pack_base is page-locked: upload straight from it
    void shutdown();

    // Lookup (layer, expert_id): returns GPU base pointer of expert (GU at ptr, DN at ptr + gu_slot_bytes),
    // or nullptr on miss. Updates LFRU counters when hit.
    const uint8_t *lookup_gu(int layer, int expert_id);
    const uint8_t *lookup_dn(int layer, int expert_id);
    const uint8_t *slot_gu(int slot_idx) const;
    const uint8_t *slot_dn(int slot_idx, int layer) const;
    int lookup_slot(int layer, int expert_id, bool touch = true);

    // Wait for copy_stream admissions before next tick reads them
    void wait_admits(void *compute_stream);
    bool admit_async(int layer, int expert_id, void *copy_stream);
    void finish_tick(void *copy_stream = nullptr);

    // Elastic VMM arbitration with KV cache:
    // Release at least `need_bytes` from the tail of the expert cache back to CUDA free VRAM.
    // Round-robin slot layout ensures every layer loses ~1-2 coldest tail slots evenly.
    // Returns bytes physically freed (0 if already at floor).
    size_t release_tail_bytes(size_t need_bytes, void *compute_stream, void *copy_stream);
    // Re-grow tail back into available free VRAM (leaving `reserve_bytes` free).
    // Returns bytes physically reclaimed.
    size_t reclaim_tail_bytes(void *compute_stream, void *copy_stream, size_t reserve_bytes);

    // Fill active slots left empty by reclaim_tail_bytes with each layer's best absent experts:
    // most used in `use_counts` [n_total_layers * n_experts] first, then best profile rank. Synchronous.
    // On a CUDA error returns false and leaves the slots it was filling empty.
    bool refill_empty_slots(void *copy_stream, const uint32_t *use_counts);
    bool resident(int layer, int expert_id) const { return map_[layer * spec_.n_experts + expert_id] >= 0; }
    // Hand the slot of resident `victim` to absent `expert`; the caller must copy the blob to the returned address.
    // Returns nullptr and changes nothing if the arguments do not describe such a swap or the layer is pinned.
    uint8_t *replace(int layer, int victim, int expert, uint32_t freq);
    // Host address of one expert's GPU-layout blob (hdr.layers[layer].slot_bytes long).
    const uint8_t *host_blob(int layer, int expert_id) const {
        return host_base_ + hdr_->layers[layer].file_offset + (size_t)expert_id * hdr_->layers[layer].slot_bytes;
    }

    int total_slots() const { return active_slots_; }
    int max_slots() const { return (int)slots_.size(); }
    static int mtp_slot_quota(); // TUFF_MTP_SLOT_QUOTA
    bool mtp_pinned() const { return mtp_pinned_; }
    const uint8_t *const *mtp_gu_table_dev() const { return d_mtp_gu_table_; }
    const uint8_t *const *mtp_dn_table_dev() const { return d_mtp_dn_table_; }
    size_t used_bytes() const { return vmm_arena_.committed_bytes(); }
    size_t reserved_bytes() const { return vmm_arena_.reserved_bytes(); }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    void reset_stats() { hits_ = 0; misses_ = 0; }

    // Count routed expert ids of one trunk layer (call only when recording a profile).
    void record_routes(int layer, const int *expert_ids, int n);
    // Write route counts as a STRP v1 profile that init() reads back.
    bool save_profile(const char *path) const;

private:
    struct Slot {
        int32_t  layer       = -1;
        int32_t  owner_layer = -1; // permanent owning layer (even when empty/evicted)
        int32_t  expert_id   = -1;
        uint64_t offset      = 0;  // byte offset in d_arena_
        uint32_t bytes       = 0;
        uint32_t freq        = 0;
        uint64_t last_tick   = 0;
        uint32_t prof_rank   = 0xffffffffu; // STRP inverse rank (lower=hotter, max=unranked)
    };

    const ExpertsGPUHeader *hdr_ = nullptr;
    const uint8_t *host_base_ = nullptr;
    bool host_pinned_ = false;
    CacheSpec spec_ = qwen4_cache_spec();
    VmmBuffer vmm_arena_;
    uint8_t *d_arena_ = nullptr;
    size_t budget_bytes_ = 0;
    size_t used_bytes_ = 0;
    size_t mtp_bytes_ = 0;
    int    active_slots_ = 0;
    int    min_active_slots_ = 0;

    // map_[layer * 256 + expert_id] -> slot index or -1
    std::vector<int32_t> map_;
    // Profile inverse rank for (layer, expert): lower=hotter, 0xffffffff=unranked.
    std::vector<uint32_t> prof_rank_;
    // Per-layer list of slot indices (open_sized: each slot matches its layer's exact byte size!)
    std::vector<std::vector<int>> layer_slots_;
    std::vector<Slot> slots_;

    uint64_t tick_ = 1;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    // Pinned host staging ring (avoids synchronous unpinned mmap cudaMemcpyAsync staging!)
    static constexpr int STAGE_SLOTS = 8;
    static constexpr size_t STAGE_BYTES = 2ULL << 20; // 2 MiB each (covers largest Q5_K/Q4_K expert)
    uint8_t *h_stage_[STAGE_SLOTS]{};
    void    *stage_ev_[STAGE_SLOTS]{};
    bool     stage_armed_[STAGE_SLOTS]{};
    int      stage_idx_ = 0;
    std::vector<uint16_t> miss_cnt_;
    std::vector<uint64_t> route_counts_; // [n_moe_layers * n_experts], not cleared by reset_stats()
    void    *ev_admit_ = nullptr; // cudaEvent_t synchronizing victim reuse & next-tick visibility
    void    *ev_use_   = nullptr; // cudaEvent_t ensuring compute finished reading victim
    bool     admit_queued_ = false;
    bool     admit_event_recorded_ = false;
    bool     opt9_ = false;

    bool mtp_pinned_ = false;
    const uint8_t **d_mtp_gu_table_ = nullptr; // [spec_.n_experts]
    const uint8_t **d_mtp_dn_table_ = nullptr; // [spec_.n_experts]
};

} // namespace leanlab
