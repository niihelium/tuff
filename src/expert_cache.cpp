#include "expert_cache.hpp"
#include "core/runtime/env_flags.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>

namespace leanlab {

ExpertCache::~ExpertCache() {
    shutdown();
}

void ExpertCache::shutdown() {
    if (ev_admit_) {
        cudaEventDestroy(static_cast<cudaEvent_t>(ev_admit_));
        ev_admit_ = nullptr;
    }
    if (ev_use_) {
        cudaEventDestroy(static_cast<cudaEvent_t>(ev_use_));
        ev_use_ = nullptr;
    }
    if (d_mtp_gu_table_) {
        cudaFree(d_mtp_gu_table_);
        d_mtp_gu_table_ = nullptr;
    }
    if (d_mtp_dn_table_) {
        cudaFree(d_mtp_dn_table_);
        d_mtp_dn_table_ = nullptr;
    }
    mtp_pinned_ = false;
    vmm_arena_.release();
    d_arena_ = nullptr;
    mtp_bytes_ = 0;
    active_slots_ = 0;
    min_active_slots_ = 0;
    for (int i = 0; i < STAGE_SLOTS; ++i) {
        if (stage_ev_[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(stage_ev_[i])); stage_ev_[i] = nullptr; }
        if (h_stage_[i])  { cudaFreeHost(h_stage_[i]); h_stage_[i] = nullptr; }
        stage_armed_[i] = false;
    }
    stage_idx_ = 0;
    std::fill(miss_cnt_.begin(), miss_cnt_.end(), (uint16_t)0);
    slots_.clear();
    for (auto &ls : layer_slots_) ls.clear();
    std::fill(map_.begin(), map_.end(), -1);
    prof_rank_.clear();
    used_bytes_ = 0;
    tick_ = 1;
    admit_queued_ = false;
    admit_event_recorded_ = false;
}

bool ExpertCache::init(const ExpertsGPUHeader &hdr,
                       const uint8_t *gpu_pack_base,
                       size_t budget_bytes,
                       const char *profile_path,
                       void *copy_stream,
                       bool pin_mtp_layer,
                       const CacheSpec &spec,
                       bool pack_pinned) {
    shutdown();
    spec_ = spec;
    opt9_ = runtime::env_on(runtime::kEnvOpt9Cache, true);
    const int max_hdr_layers =
        static_cast<int>(sizeof(hdr.layers) / sizeof(hdr.layers[0]));
    if (spec_.n_total_layers <= 0 || spec_.n_moe_layers <= 0 ||
        spec_.n_moe_layers > spec_.n_total_layers || spec_.n_experts <= 0 ||
        spec_.mtp_layer_idx < 0 || spec_.mtp_layer_idx >= spec_.n_total_layers ||
        spec_.n_total_layers > max_hdr_layers || spec_.align <= 0) {
        fprintf(stderr, "[leanlab cache] invalid CacheSpec\n");
        return false;
    }
    hdr_ = &hdr;
    host_base_ = gpu_pack_base;
    host_pinned_ = pack_pinned;
    budget_bytes_ = budget_bytes;
    map_.assign(static_cast<size_t>(spec_.n_total_layers) * spec_.n_experts, -1);
    prof_rank_.assign(static_cast<size_t>(spec_.n_total_layers) * spec_.n_experts, 0xffffffffu);
    miss_cnt_.assign(static_cast<size_t>(spec_.n_total_layers) * spec_.n_experts, 0);
    route_counts_.assign(static_cast<size_t>(spec_.n_moe_layers) * spec_.n_experts, 0);
    layer_slots_.assign(spec_.n_total_layers, {});

    if (budget_bytes_ < (64ULL << 20)) return false;
    const size_t chunk = 2ULL << 20;
    budget_bytes_ = (budget_bytes_ / chunk) * chunk;
    if (!vmm_arena_.reserve(budget_bytes_) || !vmm_arena_.ensure_committed(budget_bytes_)) {
        fprintf(stderr, "[leanlab cache] VMM reserve/commit(%zu MiB) failed\n", budget_bytes_ >> 20);
        vmm_arena_.release();
        d_arena_ = nullptr;
        return false;
    }
    d_arena_ = vmm_arena_.ptr();
    budget_bytes_ = vmm_arena_.committed_bytes();
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
        ev_admit_ = ev;
    }
    for (int i = 0; i < STAGE_SLOTS; ++i) {
        cudaMallocHost(&h_stage_[i], STAGE_BYTES);
        cudaEvent_t sev = nullptr;
        if (cudaEventCreateWithFlags(&sev, cudaEventDisableTiming) == cudaSuccess) {
            stage_ev_[i] = sev;
        }
        stage_armed_[i] = false;
    }

    // Load Strata STRP expert-profile-real.bin:
    //   24B header: magic 'STRP', u32 version=1, u32 n_layers, u32 n_experts, u32 total_pairs, u32 n_ranked
    //   followed by n_ranked * (u16 layer, u16 expert) pairs, then optional
    //   u32[header_n_layers * header_n_experts] inverse-rank table indexed by
    //   layer * header_n_experts + expert (0 = hottest).
    // Falls back gracefully to legacy u32 (layer, expert) pairs if magic != 'STRP'.
    const bool use_strp_scores = runtime::env_on(runtime::kEnvStrpScores, false);
    const bool opt9_seed = runtime::env_on(runtime::kEnvStrpScores, opt9_);
    std::vector<std::pair<int,int>> ranked;
    std::vector<uint32_t> ranked_scores;
    if (profile_path && profile_path[0]) {
        FILE *fp = fopen(profile_path, "rb");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            long fsz = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            if (fsz >= 24) {
                std::vector<uint8_t> raw((size_t)fsz);
                size_t got = fread(raw.data(), 1, (size_t)fsz, fp);
                std::vector<uint8_t> seen(static_cast<size_t>(spec_.n_total_layers) * spec_.n_experts, 0);
                uint32_t hdr_u32[6];
                memcpy(hdr_u32, raw.data(), 24);
                const bool is_strp = got >= 24 && memcmp(raw.data(), "STRP", 4) == 0;
                if (is_strp && (hdr_u32[1] != 1 || hdr_u32[3] != (uint32_t)spec_.n_experts ||
                                (hdr_u32[2] != (uint32_t)spec_.n_moe_layers &&
                                 hdr_u32[2] != (uint32_t)spec_.n_total_layers))) {
                    fprintf(stderr, "[leanlab cache] WARNING: ignoring profile %s: v%u %ux%u does not match pack %dx%d\n",
                            profile_path, hdr_u32[1], hdr_u32[2], hdr_u32[3], spec_.n_moe_layers, spec_.n_experts);
                } else if (is_strp) {
                    uint32_t n_ranked = hdr_u32[5];
                    size_t max_pairs = (got - 24) / 4;
                    uint32_t n_pairs = (n_ranked > max_pairs) ? (uint32_t)max_pairs : n_ranked;
                    // Strict bounds for the optional trailing u32 scores[n_ranked].
                    const bool scores_ok = use_strp_scores &&
                        ((size_t)24 + (size_t)n_ranked * 4 + (size_t)n_ranked * 4 <= got);
                    bool opt9_table_ok = false;
                    size_t opt9_table_off = 0;
                    uint32_t opt9_prof_layers = 0, opt9_prof_experts = 0;
                    if (opt9_) {
                        opt9_prof_layers = hdr_u32[2];
                        opt9_prof_experts = hdr_u32[3];
                        if (opt9_prof_layers > 0 && opt9_prof_layers <= (1u << 20) &&
                            opt9_prof_experts > 0 && opt9_prof_experts <= (1u << 20)) {
                            size_t pair_end = (size_t)24 + (size_t)n_ranked * 4;
                            size_t entries = (size_t)opt9_prof_layers * (size_t)opt9_prof_experts;
                            if (pair_end <= (size_t)got &&
                                entries <= ((size_t)got - pair_end) / 4) {
                                opt9_table_off = pair_end;
                                opt9_table_ok = true;
                            }
                        }
                    }
                    for (uint32_t i = 0; i < n_pairs; ++i) {
                        uint16_t pair[2];
                        memcpy(pair, raw.data() + 24 + (size_t)i * 4, 4);
                        if (pair[0] < spec_.n_total_layers && pair[1] < spec_.n_experts) {
                            int key = (int)pair[0] * spec_.n_experts + (int)pair[1];
                            if (!seen[key]) {
                                seen[key] = 1;
                                ranked.emplace_back((int)pair[0], (int)pair[1]);
                                if (!opt9_ && scores_ok) {
                                    uint32_t score = 0;
                                    memcpy(&score,
                                           raw.data() + 24 + (size_t)n_ranked * 4 + (size_t)i * 4,
                                           4);
                                    ranked_scores.push_back(score);
                                }
                            }
                        }
                    }
                    if (opt9_ && opt9_table_ok) {
                        const int lmax = std::min<int>(spec_.n_total_layers, (int)opt9_prof_layers);
                        const int emax = std::min<int>(spec_.n_experts, (int)opt9_prof_experts);
                        for (int l = 0; l < lmax; ++l) {
                            for (int e = 0; e < emax; ++e) {
                                uint32_t rank = 0;
                                memcpy(&rank,
                                       raw.data() + opt9_table_off +
                                           ((size_t)l * opt9_prof_experts + (size_t)e) * 4,
                                       4);
                                prof_rank_[(size_t)l * spec_.n_experts + e] = rank;
                            }
                        }
                    }
                } else if (got >= 8) {
                    size_t n_u32 = got / 4;
                    const uint32_t *buf = reinterpret_cast<const uint32_t *>(raw.data());
                    size_t start = (buf[0] > (uint32_t)spec_.n_total_layers) ? 4 : 0;
                    for (size_t i = start; i + 1 < n_u32; i += 2) {
                        if (buf[i] < (uint32_t)spec_.n_moe_layers && buf[i + 1] < (uint32_t)spec_.n_experts) {
                            int key = (int)buf[i] * spec_.n_experts + (int)buf[i + 1];
                            if (!seen[key]) {
                                seen[key] = 1;
                                ranked.emplace_back((int)buf[i], (int)buf[i + 1]);
                            }
                        }
                    }
                }
            }
            fclose(fp);
        } else {
            fprintf(stderr, "[leanlab cache] WARNING: cannot open profile %s\n", profile_path);
        }
    }
    if (opt9_) {
        // Fallback rank order if the trailing table was absent/incomplete, then
        // populate Opt9 seed priorities (lower inverse rank => higher freq).
        for (size_t ri = 0; ri < ranked.size(); ++ri) {
            size_t key = (size_t)ranked[ri].first * spec_.n_experts + ranked[ri].second;
            if (prof_rank_[key] == 0xffffffffu) prof_rank_[key] = (uint32_t)ri;
        }
        if (opt9_seed && ranked_scores.size() != ranked.size()) {
            ranked_scores.clear();
            ranked_scores.reserve(ranked.size());
            for (size_t ri = 0; ri < ranked.size(); ++ri) {
                size_t key = (size_t)ranked[ri].first * spec_.n_experts + ranked[ri].second;
                ranked_scores.push_back(prof_rank_[key]);
            }
        }
    }

    // Optionally pin ALL experts of the MTP layer permanently at the
    // front of d_arena_, with GPU pointer tables for zero-round-trip CUDA Graph indexing.
    cudaStream_t st = copy_stream ? (cudaStream_t)copy_stream : (cudaStream_t)0;
    size_t cursor = 0;
    size_t mtp_bytes = 0;
    int preloaded = 0;
    std::vector<size_t> next_free(spec_.n_total_layers, 0);

    if (pin_mtp_layer) {
        const size_t mtp_sb = hdr.layers[spec_.mtp_layer_idx].slot_bytes;
        const size_t mtp_stride = (size_t)q4_align_up(mtp_sb, (uint64_t)spec_.align);
        const size_t req_mtp_bytes = (size_t)spec_.n_experts * mtp_stride;
        if (mtp_sb == 0) {
            fprintf(stderr, "[leanlab cache] WARNING: cannot pin MTP layer %d (slot_bytes=0); falling back to unpinned proportional layout\n",
                    spec_.mtp_layer_idx);
        } else if (budget_bytes_ < req_mtp_bytes) {
            fprintf(stderr, "[leanlab cache] WARNING: budget %.1f MiB too small to pin all %d MTP layer %d experts (need %.1f MiB); falling back to unpinned proportional layout\n",
                    (double)budget_bytes_ / (1024.0 * 1024.0), spec_.n_experts, spec_.mtp_layer_idx,
                    (double)req_mtp_bytes / (1024.0 * 1024.0));
        } else {
            const size_t table_bytes = (size_t)spec_.n_experts * sizeof(const uint8_t *);
            cudaError_t e1 = cudaMalloc(reinterpret_cast<void **>(&d_mtp_gu_table_), table_bytes);
            cudaError_t e2 = (e1 == cudaSuccess)
                ? cudaMalloc(reinterpret_cast<void **>(&d_mtp_dn_table_), table_bytes)
                : e1;
            if (e1 != cudaSuccess || e2 != cudaSuccess) {
                if (d_mtp_gu_table_) { cudaFree(d_mtp_gu_table_); d_mtp_gu_table_ = nullptr; }
                if (d_mtp_dn_table_) { cudaFree(d_mtp_dn_table_); d_mtp_dn_table_ = nullptr; }
                fprintf(stderr, "[leanlab cache] WARNING: failed to allocate MTP device pointer tables; falling back to unpinned proportional layout\n");
            } else {
                std::vector<const uint8_t *> h_mtp_gu(spec_.n_experts);
                std::vector<const uint8_t *> h_mtp_dn(spec_.n_experts);
                const size_t mtp_gu_sb = hdr.layers[spec_.mtp_layer_idx].gu_slot_bytes;
                const uint64_t mtp_file_off = hdr.layers[spec_.mtp_layer_idx].file_offset;
                for (int e = 0; e < spec_.n_experts; ++e) {
                    Slot s{};
                    s.layer = spec_.mtp_layer_idx;
                    s.owner_layer = spec_.mtp_layer_idx;
                    s.expert_id = e;
                    s.offset = cursor;
                    s.bytes = (uint32_t)mtp_sb;
                    s.freq = 4;
                    s.last_tick = tick_;
                    if (opt9_) s.prof_rank = prof_rank_[(size_t)spec_.mtp_layer_idx * spec_.n_experts + e];
                    int si = (int)slots_.size();
                    slots_.push_back(s);
                    layer_slots_[spec_.mtp_layer_idx].push_back(si);
                    map_[spec_.mtp_layer_idx * spec_.n_experts + e] = si;

                    uint8_t *dst = d_arena_ + cursor;
                    const uint8_t *src = host_base_ + mtp_file_off + (size_t)e * mtp_sb;
                    cudaMemcpyAsync(dst, src, mtp_sb, cudaMemcpyHostToDevice, st);
                    h_mtp_gu[e] = dst;
                    h_mtp_dn[e] = dst + mtp_gu_sb;
                    cursor += mtp_stride;
                    preloaded++;
                }
                cudaMemcpyAsync(d_mtp_gu_table_, h_mtp_gu.data(), table_bytes, cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(d_mtp_dn_table_, h_mtp_dn.data(), table_bytes, cudaMemcpyHostToDevice, st);
                next_free[spec_.mtp_layer_idx] = layer_slots_[spec_.mtp_layer_idx].size();
                mtp_bytes = cursor;
                mtp_bytes_ = cursor;
                min_active_slots_ = spec_.n_experts;
                mtp_pinned_ = true;
            }
        }
    }

    // Allocate remaining budget proportionally across trunk MoE layers when MTP is
    // pinned, or across all layers when unpinned.
    const int n_alloc_layers = mtp_pinned_ ? spec_.n_moe_layers : spec_.n_total_layers;
    const size_t avail_bytes = mtp_pinned_ ? (budget_bytes_ - mtp_bytes) : budget_bytes_;
    uint64_t total_model_bytes = 0;
    for (int l = 0; l < n_alloc_layers; ++l) {
        total_model_bytes += (uint64_t)spec_.n_experts * hdr.layers[l].slot_bytes;
    }

    std::vector<int> target_slots(spec_.n_total_layers, 0);
    if (total_model_bytes > 0 && avail_bytes > 0) {
        if (opt9_ && !ranked.empty()) {
            auto stride_of = [&](int l) -> size_t {
                return (size_t)q4_align_up(hdr.layers[l].slot_bytes, (uint64_t)spec_.align);
            };
            size_t sim_cursor = cursor;
            bool rank_complete = true;
            // Profiles rank trunk layers only, so the unpinned MTP layer needs an explicit share.
            if (!mtp_pinned_ && hdr.layers[spec_.mtp_layer_idx].slot_bytes > 0) {
                const int l = spec_.mtp_layer_idx;
                target_slots[l] = std::clamp(mtp_slot_quota(), 0, spec_.n_experts);
                sim_cursor += (size_t)target_slots[l] * stride_of(l);
            }
            for (const auto &pr : ranked) {
                int l = pr.first;
                if (l < 0 || l >= n_alloc_layers) continue;
                if (mtp_pinned_ && l == spec_.mtp_layer_idx) continue;
                if (hdr.layers[l].slot_bytes == 0 || target_slots[l] >= spec_.n_experts) continue;
                size_t stride = stride_of(l);
                if (sim_cursor + stride > budget_bytes_) {
                    rank_complete = false;
                    break;
                }
                target_slots[l]++;
                sim_cursor += stride;
            }
            // Partial profile: spend any remaining budget round-robin.
            if (rank_complete) {
                bool progress = true;
                while (progress) {
                    progress = false;
                    for (int l = 0; l < n_alloc_layers; ++l) {
                        if (hdr.layers[l].slot_bytes == 0) continue;
                        if (mtp_pinned_ && l == spec_.mtp_layer_idx) continue;
                        if (target_slots[l] >= spec_.n_experts) continue;
                        size_t stride = stride_of(l);
                        if (sim_cursor + stride > budget_bytes_) continue;
                        target_slots[l]++;
                        sim_cursor += stride;
                        progress = true;
                    }
                }
            }
            // Guarantee at least one slot per MoE layer so eviction has a victim.
            for (int l = 0; l < n_alloc_layers; ++l) {
                if (hdr.layers[l].slot_bytes == 0) continue;
                if (mtp_pinned_ && l == spec_.mtp_layer_idx) continue;
                if (target_slots[l] > 0) continue;
                size_t need = stride_of(l);
                while (sim_cursor + need > budget_bytes_) {
                    int donor = -1, donor_target = 1;
                    for (int d = 0; d < n_alloc_layers; ++d) {
                        if (target_slots[d] > donor_target) {
                            donor_target = target_slots[d];
                            donor = d;
                        }
                    }
                    if (donor < 0) break;
                    target_slots[donor]--;
                    sim_cursor -= stride_of(donor);
                }
                if (sim_cursor + need <= budget_bytes_) {
                    target_slots[l] = 1;
                    sim_cursor += need;
                }
            }
        } else {
            for (int l = 0; l < n_alloc_layers; ++l) {
                if (hdr.layers[l].slot_bytes == 0) continue;
                double frac = (double)((uint64_t)spec_.n_experts * hdr.layers[l].slot_bytes) / (double)total_model_bytes;
                size_t l_budget = (size_t)(frac * (double)avail_bytes);
                int n = (int)(l_budget / hdr.layers[l].slot_bytes);
                if (n > spec_.n_experts) n = spec_.n_experts;
                target_slots[l] = n;
            }
        }
    }

    // Reserve slots round-robin by rank k across layers so shrinking tail 2 MiB VMM slabs
    // to feed elastic KV growth trims ~1-2 coldest slots evenly from every layer!
    int max_k = 0;
    for (int l = 0; l < n_alloc_layers; ++l) {
        if (target_slots[l] > max_k) max_k = target_slots[l];
    }
    for (int k = 0; k < max_k; ++k) {
        for (int l = 0; l < n_alloc_layers; ++l) {
            if (k >= target_slots[l]) continue;
            size_t sb = hdr.layers[l].slot_bytes;
            if (sb == 0 || cursor + sb > budget_bytes_) continue;
            Slot s{};
            s.layer = -1;
            s.owner_layer = l;
            s.expert_id = -1;
            s.offset = cursor;
            s.bytes = (uint32_t)sb;
            s.freq = 0;
            s.last_tick = 0;
            int idx = (int)slots_.size();
            slots_.push_back(s);
            layer_slots_[l].push_back(idx);
            cursor += q4_align_up(sb, (uint64_t)spec_.align);
        }
    }
    used_bytes_ = cursor;
    active_slots_ = (int)slots_.size();
    if (opt9_) {
        int min_trunk_layers = 0;
        for (int l = 0; l < n_alloc_layers; ++l) {
            if (target_slots[l] > 0) min_trunk_layers++;
        }
        int min_total = (mtp_pinned_ ? spec_.n_experts : 0) + min_trunk_layers;
        if (min_total > min_active_slots_) min_active_slots_ = min_total;
    }

    uint32_t max_profile_score = 0;
    for (uint32_t sc : ranked_scores) {
        if (sc > max_profile_score) max_profile_score = sc;
    }

    // Pre-populate remaining slots using ranked profile first, then sequential 0..N-1
    for (size_t ri = 0; ri < ranked.size(); ++ri) {
        int l = ranked[ri].first, e = ranked[ri].second;
        if (mtp_pinned_ && l == spec_.mtp_layer_idx) continue;
        if (next_free[l] >= layer_slots_[l].size()) continue;
        if (map_[l * spec_.n_experts + e] >= 0) continue;
        int si = layer_slots_[l][next_free[l]++];
        Slot &s = slots_[si];
        s.layer = l;
        s.expert_id = e;
        s.freq = 4;
        if (opt9_ && ri < ranked_scores.size() && max_profile_score > 0) {
            // STRP trailing table is an inverse-rank table: rank 0 is hottest.
            uint32_t rank = std::min<uint32_t>(ranked_scores[ri], max_profile_score);
            uint64_t seeded = 4u + (uint64_t)(max_profile_score - rank) * 1020u / max_profile_score;
            s.freq = (uint32_t)std::min<uint64_t>(seeded, 65535u);
        } else if (!opt9_ && ri < ranked_scores.size() && max_profile_score > 0) {
            // Seed initial usage/eviction priority from the STRP profile score:
            // linearly map [0, max_score] -> [4, 1024] so profile-hot experts start
            // above the legacy freq=4 seed while cold/sequential slots stay at 4/1.
            uint64_t seeded = 4u + (uint64_t)ranked_scores[ri] * 1020u / max_profile_score;
            s.freq = (uint32_t)std::min<uint64_t>(seeded, 65535u);
        }
        if (opt9_) s.prof_rank = prof_rank_[(size_t)l * spec_.n_experts + e];
        s.last_tick = tick_;
        map_[l * spec_.n_experts + e] = si;
        const uint8_t *src = host_base_ + hdr.layers[l].file_offset + (size_t)e * hdr.layers[l].slot_bytes;
        cudaMemcpyAsync(d_arena_ + s.offset, src, s.bytes, cudaMemcpyHostToDevice, st);
        preloaded++;
    }
    for (int l = 0; l < n_alloc_layers; ++l) {
        for (int e = 0; e < spec_.n_experts && next_free[l] < layer_slots_[l].size(); ++e) {
            if (map_[l * spec_.n_experts + e] >= 0) continue;
            int si = layer_slots_[l][next_free[l]++];
            Slot &s = slots_[si];
            s.layer = l;
            s.expert_id = e;
            s.freq = 1;
            if (opt9_) s.prof_rank = prof_rank_[(size_t)l * spec_.n_experts + e];
            s.last_tick = tick_;
            map_[l * spec_.n_experts + e] = si;
            const uint8_t *src = host_base_ + hdr.layers[l].file_offset + (size_t)e * hdr.layers[l].slot_bytes;
            cudaMemcpyAsync(d_arena_ + s.offset, src, s.bytes, cudaMemcpyHostToDevice, st);
            preloaded++;
        }
    }
    cudaStreamSynchronize(st);

    double avg_mib = slots_.empty() ? 0.0 : ((double)used_bytes_ / (double)slots_.size()) / (1024.0 * 1024.0);
    if (mtp_pinned_) {
        int trunk_slots = (int)slots_.size() - spec_.n_experts;
        fprintf(stderr, "[leanlab cache] open_sized: %d trunk slots + %d pinned MTP (%.1f MiB total, %.1f MiB MTP, %.2f MiB/slot avg, %zu profile pairs, %d preloaded)\n",
                trunk_slots, spec_.n_experts, (double)used_bytes_ / (1024.0 * 1024.0),
                (double)mtp_bytes / (1024.0 * 1024.0), avg_mib, ranked.size(), preloaded);
    } else {
        fprintf(stderr, "[leanlab cache] open_sized: %d slots (%.1f MiB VRAM, %.2f MiB/slot avg, %zu profile pairs, %d preloaded)\n",
                (int)slots_.size(), (double)used_bytes_ / (1024.0 * 1024.0), avg_mib, ranked.size(), preloaded);
    }
    return true;
}

int ExpertCache::mtp_slot_quota() {
    return runtime::env_int(runtime::kEnvMtpSlotQuota, 0);
}

int ExpertCache::lookup_slot(int layer, int expert_id, bool touch) {
    if (layer < 0 || layer >= spec_.n_total_layers || expert_id < 0 || expert_id >= spec_.n_experts) return -1;
    int si = map_[layer * spec_.n_experts + expert_id];
    if (si >= 0) {
        hits_++;
        if (touch) {
            slots_[si].freq = std::min<uint32_t>(slots_[si].freq + 1, 65535);
            slots_[si].last_tick = tick_;
        }
    } else {
        misses_++;
    }
    return si;
}

void ExpertCache::record_routes(int layer, const int *expert_ids, int n) {
    if (layer < 0 || layer >= spec_.n_moe_layers) return;
    uint64_t *counts = route_counts_.data() + (size_t)layer * spec_.n_experts;
    for (int i = 0; i < n; ++i) {
        if (expert_ids[i] >= 0 && expert_ids[i] < spec_.n_experts) counts[expert_ids[i]]++;
    }
}

bool ExpertCache::save_profile(const char *path) const {
    const uint32_t n = (uint32_t)route_counts_.size();
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    // Keys start in (layer, expert) order, so a stable sort gives the tie-break.
    std::stable_sort(order.begin(), order.end(),
                     [&](uint32_t a, uint32_t b) { return route_counts_[a] > route_counts_[b]; });

    std::vector<uint32_t> out(6 + 2 * (size_t)n);
    memcpy(out.data(), "STRP", 4);
    out[1] = 1;
    out[2] = (uint32_t)spec_.n_moe_layers;
    out[3] = (uint32_t)spec_.n_experts;
    out[4] = n;
    out[5] = n;
    for (uint32_t r = 0; r < n; ++r) {
        const uint16_t pair[2] = {(uint16_t)(order[r] / spec_.n_experts), (uint16_t)(order[r] % spec_.n_experts)};
        memcpy(&out[6 + r], pair, 4);
        out[6 + n + order[r]] = r;
    }

    // Write then rename, so a failed write never truncates an existing profile.
    const std::string tmp = std::string(path) + ".tmp";
    FILE *fp = fopen(tmp.c_str(), "wb");
    bool ok = fp && fwrite(out.data(), 4, out.size(), fp) == out.size();
    if (fp && fclose(fp) != 0) ok = false;
    if (ok && rename(tmp.c_str(), path) == 0) return true;
    perror(path);
    if (fp) remove(tmp.c_str());
    return false;
}

const uint8_t *ExpertCache::slot_gu(int slot_idx) const {
    if (slot_idx < 0 || slot_idx >= (int)slots_.size()) return nullptr;
    return d_arena_ + slots_[slot_idx].offset;
}

const uint8_t *ExpertCache::slot_dn(int slot_idx, int layer) const {
    if (slot_idx < 0 || slot_idx >= (int)slots_.size()) return nullptr;
    return d_arena_ + slots_[slot_idx].offset + hdr_->layers[layer].gu_slot_bytes;
}

const uint8_t *ExpertCache::lookup_gu(int layer, int expert_id) {
    int si = lookup_slot(layer, expert_id, true);
    if (si < 0) return nullptr;
    return d_arena_ + slots_[si].offset;
}

const uint8_t *ExpertCache::lookup_dn(int layer, int expert_id) {
    if (layer < 0 || layer >= spec_.n_total_layers || expert_id < 0 || expert_id >= spec_.n_experts) return nullptr;
    int si = map_[layer * spec_.n_experts + expert_id];
    if (si < 0) return nullptr;
    return d_arena_ + slots_[si].offset + hdr_->layers[layer].gu_slot_bytes;
}

bool ExpertCache::admit_async(int layer, int expert_id, void *copy_stream) {
    if (!d_arena_ || layer < 0 || layer >= spec_.n_total_layers || expert_id < 0 || expert_id >= spec_.n_experts) return false;
    if (mtp_pinned_ && layer == spec_.mtp_layer_idx) return false;
    const int key = layer * spec_.n_experts + expert_id;
    if (map_[key] >= 0) return false;
    // Hysteresis gate: admit only experts missed >= 2 times (cuts 1-off PCIe churn!)
    if (++miss_cnt_[key] < 2) return false;
    // Non-blocking pinned staging ring: if the next slot's DMA is still in-flight, defer admission!
    const int ss = stage_idx_;
    if (!h_stage_[ss] || !stage_ev_[ss]) return false;
    if (stage_armed_[ss] && cudaEventQuery(static_cast<cudaEvent_t>(stage_ev_[ss])) != cudaSuccess) {
        return false; // zero host stall, zero PCIe saturation!
    }
    auto &ls = layer_slots_[layer];
    if (ls.empty()) return false;

    // Pick LFRU victim within this layer (never evict slots touched in current or previous tick)
    int best_si = -1;
    uint32_t best_freq = 0xffffffffu;
    uint32_t best_rank = 0;
    uint64_t best_tick = 0xffffffffffffffffULL;
    for (int si : ls) {
        const Slot &s = slots_[si];
        if (s.last_tick > 0 && s.last_tick + 1 >= tick_) continue;
        bool better = (best_si < 0);
        if (!better) {
            if (opt9_) {
                better = (s.freq < best_freq) ||
                         (s.freq == best_freq &&
                          (s.prof_rank > best_rank ||
                           (s.prof_rank == best_rank && s.last_tick < best_tick)));
            } else {
                better = (s.freq < best_freq) ||
                         (s.freq == best_freq && s.last_tick < best_tick);
            }
        }
        if (better) {
            best_freq = s.freq;
            best_rank = s.prof_rank;
            best_tick = s.last_tick;
            best_si = si;
        }
    }
    if (best_si < 0 || slots_[best_si].bytes > STAGE_BYTES) return false;
    Slot &v = slots_[best_si];
    if (v.layer >= 0 && v.expert_id >= 0) {
        map_[v.layer * spec_.n_experts + v.expert_id] = -1;
    }
    v.layer = layer;
    v.expert_id = expert_id;
    v.freq = 2;
    if (opt9_) v.prof_rank = prof_rank_[key];
    v.last_tick = tick_;
    map_[key] = best_si;
    miss_cnt_[key] = 0;

    const uint8_t *src = host_base_ + hdr_->layers[layer].file_offset + (size_t)expert_id * hdr_->layers[layer].slot_bytes;
    if (!host_pinned_) {
        memcpy(h_stage_[ss], src, v.bytes);
        src = h_stage_[ss];
    }
    cudaStream_t cst = copy_stream ? (cudaStream_t)copy_stream : (cudaStream_t)0;
    cudaMemcpyAsync(d_arena_ + v.offset, src, v.bytes, cudaMemcpyHostToDevice, cst);
    cudaEventRecord(static_cast<cudaEvent_t>(stage_ev_[ss]), cst);
    stage_armed_[ss] = true;
    stage_idx_ = (ss + 1) % STAGE_SLOTS;
    admit_queued_ = true;
    return true;
}

void ExpertCache::finish_tick(void *copy_stream) {
    if (ev_admit_ && admit_queued_) {
        cudaStream_t st = copy_stream ? (cudaStream_t)copy_stream : (cudaStream_t)0;
        cudaEventRecord(static_cast<cudaEvent_t>(ev_admit_), st);
        admit_event_recorded_ = true;
        admit_queued_ = false;
    }
    tick_++;
    if ((tick_ & 63ULL) == 0) {
        for (int i = 0; i < active_slots_; ++i) slots_[i].freq >>= 1;
    }
}

size_t ExpertCache::release_tail_bytes(size_t need_bytes, void *compute_stream, void *copy_stream) {
    const size_t chunk = vmm_arena_.granularity();
    const size_t cur = vmm_arena_.committed_bytes();
    if (need_bytes == 0 || chunk == 0 || cur == 0 || !d_arena_) return 0;

    // Preserve pinned MTP layer plus a minimum working floor so decode keeps running cleanly.
    size_t floor_raw = std::max<size_t>(mtp_bytes_, (size_t)spec_.reserve_mib << 20);
    if (opt9_ && min_active_slots_ > 0 && (size_t)min_active_slots_ <= slots_.size()) {
        const Slot &last_keep = slots_[min_active_slots_ - 1];
        const size_t protected_end = last_keep.offset + last_keep.bytes;
        if (protected_end > floor_raw) floor_raw = protected_end;
    }
    const size_t min_keep = ((floor_raw + chunk - 1) / chunk) * chunk;
    if (cur <= min_keep) return 0;

    const size_t max_give = cur - min_keep;
    size_t give = ((need_bytes + chunk - 1) / chunk) * chunk;
    if (give > max_give) give = max_give;
    const size_t target = cur - give;

    // Ensure no kernel or async admit DMA reads/writes any tail slot being unmapped.
    if (compute_stream) cudaStreamSynchronize(static_cast<cudaStream_t>(compute_stream));
    if (copy_stream)    cudaStreamSynchronize(static_cast<cudaStream_t>(copy_stream));
    admit_queued_ = false;
    admit_event_recorded_ = false;
    for (int i = 0; i < STAGE_SLOTS; ++i) stage_armed_[i] = false;

    const int before_slots = active_slots_;
    while (active_slots_ > min_active_slots_) {
        const int si = active_slots_ - 1;
        Slot &s = slots_[si];
        if (s.offset + s.bytes <= target) break;
        if (s.layer >= 0 && s.expert_id >= 0) {
            map_[s.layer * spec_.n_experts + s.expert_id] = -1;
            s.layer = -1;
            s.expert_id = -1;
            s.freq = 0;
            s.last_tick = 0;
        }
        auto &ls = layer_slots_[s.owner_layer];
        if (!ls.empty() && ls.back() == si) {
            ls.pop_back();
        } else {
            auto it = std::find(ls.begin(), ls.end(), si);
            if (it != ls.end()) ls.erase(it);
        }
        active_slots_--;
    }

    (void)vmm_arena_.shrink_to(target);
    const size_t freed = cur - vmm_arena_.committed_bytes();
    if (freed > 0) {
        fprintf(stderr, "[leanlab cache] elastic yield: -%.1f MiB to KV (slots %d -> %d, cache %.1f MiB)\n",
                (double)freed / (1024.0 * 1024.0), before_slots, active_slots_,
                (double)vmm_arena_.committed_bytes() / (1024.0 * 1024.0));
    }
    return freed;
}

size_t ExpertCache::reclaim_tail_bytes(void *compute_stream, void *copy_stream, size_t reserve_bytes) {
    const size_t chunk = vmm_arena_.granularity();
    const size_t cur = vmm_arena_.committed_bytes();
    const size_t resv = vmm_arena_.reserved_bytes();
    if (chunk == 0 || cur >= resv || !d_arena_) return 0;

    const size_t free_b = vmm_query_free_vram();
    if (free_b <= reserve_bytes + chunk) return 0;
    size_t grow = ((free_b - reserve_bytes) / chunk) * chunk;
    if (cur + grow > resv) grow = resv - cur;
    if (grow == 0) return 0;

    if (compute_stream) cudaStreamSynchronize(static_cast<cudaStream_t>(compute_stream));
    if (copy_stream)    cudaStreamSynchronize(static_cast<cudaStream_t>(copy_stream));

    const int before_slots = active_slots_;
    (void)vmm_arena_.ensure_committed(cur + grow);
    const size_t now = vmm_arena_.committed_bytes();
    while (active_slots_ < (int)slots_.size()) {
        const Slot &s = slots_[active_slots_];
        if (s.offset + s.bytes > now) break;
        layer_slots_[s.owner_layer].push_back(active_slots_);
        active_slots_++;
    }
    const size_t gained = now - cur;
    if (gained > 0) {
        fprintf(stderr, "[leanlab cache] elastic reclaim: +%.1f MiB from KV (slots %d -> %d, cache %.1f MiB)\n",
                (double)gained / (1024.0 * 1024.0), before_slots, active_slots_,
                (double)now / (1024.0 * 1024.0));
    }
    return gained;
}

uint8_t *ExpertCache::replace(int layer, int victim, int expert, uint32_t freq) {
    if (!d_arena_ || layer < 0 || layer >= spec_.n_total_layers || victim < 0 || victim >= spec_.n_experts ||
        expert < 0 || expert >= spec_.n_experts) return nullptr;
    if (mtp_pinned_ && layer == spec_.mtp_layer_idx) return nullptr; // device tables point at these slots
    int32_t *map = map_.data() + (size_t)layer * spec_.n_experts;
    const int si = map[victim];
    if (si < 0 || si >= active_slots_ || map[expert] >= 0) return nullptr;
    Slot &s = slots_[si];
    if (s.layer != layer || s.expert_id != victim) return nullptr;
    map[victim] = -1;
    map[expert] = si;
    s.expert_id = expert;
    s.freq = std::min<uint32_t>(freq, 65535);
    s.last_tick = tick_;
    s.prof_rank = prof_rank_[(size_t)layer * spec_.n_experts + expert];
    return d_arena_ + s.offset;
}

bool ExpertCache::refill_empty_slots(void *copy_stream, const uint32_t *use_counts) {
    if (!d_arena_ || !use_counts) return false;
    cudaStream_t st = static_cast<cudaStream_t>(copy_stream);
    std::vector<int> filled;
    bool ok = true;
    for (int l = 0; ok && l < spec_.n_total_layers; ++l) {
        const size_t base = (size_t)l * spec_.n_experts;
        std::vector<int> absent;
        for (int si : layer_slots_[l]) {
            Slot &s = slots_[si];
            if (s.expert_id >= 0) continue;
            if (absent.empty()) { // first empty slot: worst-to-best order, taken from the back
                for (int e = spec_.n_experts - 1; e >= 0; --e) if (map_[base + e] < 0) absent.push_back(e);
                std::stable_sort(absent.begin(), absent.end(),
                                 [&](int a, int b) {
                                     const uint32_t ca = use_counts[base + a], cb = use_counts[base + b];
                                     return ca != cb ? ca < cb : prof_rank_[base + a] > prof_rank_[base + b];
                                 });
            }
            if (absent.empty()) break;
            const int e = absent.back();
            absent.pop_back();
            s.layer = l;
            s.expert_id = e;
            s.freq = 4;
            s.last_tick = tick_;
            s.prof_rank = prof_rank_[base + e];
            map_[base + e] = si;
            filled.push_back(si);
            ok = cudaMemcpyAsync(d_arena_ + s.offset, host_blob(l, e), s.bytes, cudaMemcpyHostToDevice, st) == cudaSuccess;
            if (!ok) break;
        }
    }
    ok = (cudaStreamSynchronize(st) == cudaSuccess) && ok;
    if (ok) return true;
    for (int si : filled) { // contents unknown: leave these slots empty
        Slot &s = slots_[si];
        map_[(size_t)s.layer * spec_.n_experts + s.expert_id] = -1;
        s.layer = s.expert_id = -1;
        s.freq = 0;
        s.last_tick = 0;
    }
    return false;
}

void ExpertCache::wait_admits(void *compute_stream) {
    if (ev_admit_ && admit_event_recorded_) {
        cudaStream_t st = compute_stream ? (cudaStream_t)compute_stream : (cudaStream_t)0;
        cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(ev_admit_), 0);
        admit_event_recorded_ = false;
    }
}

} // namespace leanlab
