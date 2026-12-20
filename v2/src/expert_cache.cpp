#include "expert_cache.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>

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
    if (d_arena_) {
        cudaFree(d_arena_);
        d_arena_ = nullptr;
    }
    for (int i = 0; i < STAGE_SLOTS; ++i) {
        if (stage_ev_[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(stage_ev_[i])); stage_ev_[i] = nullptr; }
        if (h_stage_[i])  { cudaFreeHost(h_stage_[i]); h_stage_[i] = nullptr; }
        stage_armed_[i] = false;
    }
    stage_idx_ = 0;
    std::fill_n(miss_cnt_, Q4_TOTAL_LAYERS * Q4_N_EXPERTS, (uint16_t)0);
    slots_.clear();
    for (int l = 0; l < Q4_TOTAL_LAYERS; ++l) layer_slots_[l].clear();
    std::fill_n(map_, Q4_TOTAL_LAYERS * Q4_N_EXPERTS, -1);
    used_bytes_ = 0;
    tick_ = 1;
    admit_queued_ = false;
    admit_event_recorded_ = false;
}

bool ExpertCache::init(const ExpertsGPUHeader &hdr,
                       const uint8_t *gpu_pack_base,
                       size_t budget_bytes,
                       const char *profile_path,
                       void *copy_stream) {
    shutdown();
    hdr_ = &hdr;
    host_base_ = gpu_pack_base;
    budget_bytes_ = budget_bytes;
    std::fill_n(map_, Q4_TOTAL_LAYERS * Q4_N_EXPERTS, -1);

    if (budget_bytes_ < (64ULL << 20)) return false;
    if (cudaMalloc(&d_arena_, budget_bytes_) != cudaSuccess) {
        fprintf(stderr, "[leanlab cache] cudaMalloc(%zu MiB) failed\n", budget_bytes_ >> 20);
        d_arena_ = nullptr;
        return false;
    }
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
    //   followed by n_ranked * (u16 layer, u16 expert) pairs, then optional u32 scores[n_ranked].
    // Falls back gracefully to legacy u32 (layer, expert) pairs if magic != 'STRP'.
    std::vector<std::pair<int,int>> ranked;
    if (profile_path && profile_path[0]) {
        FILE *fp = fopen(profile_path, "rb");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            long fsz = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            if (fsz >= 24) {
                std::vector<uint8_t> raw((size_t)fsz);
                size_t got = fread(raw.data(), 1, (size_t)fsz, fp);
                std::vector<uint8_t> seen(Q4_TOTAL_LAYERS * Q4_N_EXPERTS, 0);
                if (got >= 24 && memcmp(raw.data(), "STRP", 4) == 0) {
                    uint32_t hdr_u32[6];
                    memcpy(hdr_u32, raw.data(), 24);
                    uint32_t n_ranked = hdr_u32[5];
                    size_t max_pairs = (got - 24) / 4;
                    if (n_ranked > max_pairs) n_ranked = (uint32_t)max_pairs;
                    for (uint32_t i = 0; i < n_ranked; ++i) {
                        uint16_t pair[2];
                        memcpy(pair, raw.data() + 24 + (size_t)i * 4, 4);
                        if (pair[0] < Q4_TOTAL_LAYERS && pair[1] < Q4_N_EXPERTS) {
                            int key = (int)pair[0] * Q4_N_EXPERTS + (int)pair[1];
                            if (!seen[key]) {
                                seen[key] = 1;
                                ranked.emplace_back((int)pair[0], (int)pair[1]);
                            }
                        }
                    }
                } else if (got >= 8) {
                    size_t n_u32 = got / 4;
                    const uint32_t *buf = reinterpret_cast<const uint32_t *>(raw.data());
                    size_t start = (buf[0] > Q4_TOTAL_LAYERS) ? 4 : 0;
                    for (size_t i = start; i + 1 < n_u32; i += 2) {
                        if (buf[i] < Q4_N_LAYERS && buf[i + 1] < Q4_N_EXPERTS) {
                            int key = (int)buf[i] * Q4_N_EXPERTS + (int)buf[i + 1];
                            if (!seen[key]) {
                                seen[key] = 1;
                                ranked.emplace_back((int)buf[i], (int)buf[i + 1]);
                            }
                        }
                    }
                }
            }
            fclose(fp);
        }
    }

    // Always fill remaining layers uniformly so every layer gets proportional VRAM slots!
    // First allocate exact per-layer open_sized slots from budget proportionally to (n_experts * slot_bytes),
    // ensuring minimum 8 slots per trunk layer (0..39) and 4 slots for MTP (40) if budget permits.
    uint64_t total_model_bytes = 0;
    for (int l = 0; l < Q4_TOTAL_LAYERS; ++l) {
        total_model_bytes += (uint64_t)Q4_N_EXPERTS * hdr.layers[l].slot_bytes;
    }

    size_t cursor = 0;
    int target_slots[Q4_TOTAL_LAYERS] = {0};
    for (int l = 0; l < Q4_TOTAL_LAYERS; ++l) {
        double frac = (double)((uint64_t)Q4_N_EXPERTS * hdr.layers[l].slot_bytes) / (double)total_model_bytes;
        size_t l_budget = (size_t)(frac * (double)budget_bytes_);
        int n = (int)(l_budget / hdr.layers[l].slot_bytes);
        if (n > Q4_N_EXPERTS) n = Q4_N_EXPERTS;
        target_slots[l] = n;
    }

    // Reserve slots per layer tightly aligned to 128B (zero wasted worst-case padding!)
    cudaStream_t st = copy_stream ? (cudaStream_t)copy_stream : (cudaStream_t)0;
    for (int l = 0; l < Q4_TOTAL_LAYERS; ++l) {
        size_t sb = hdr.layers[l].slot_bytes;
        for (int k = 0; k < target_slots[l]; ++k) {
            if (cursor + sb > budget_bytes_) break;
            Slot s{};
            s.layer = -1;
            s.expert_id = -1;
            s.offset = cursor;
            s.bytes = (uint32_t)sb;
            s.freq = 0;
            s.last_tick = 0;
            int idx = (int)slots_.size();
            slots_.push_back(s);
            layer_slots_[l].push_back(idx);
            cursor += q4_align_up(sb, Q4P_ALIGN);
        }
    }
    used_bytes_ = cursor;

    // Pre-populate slots using ranked profile first, then sequential 0..N-1
    std::vector<size_t> next_free(Q4_TOTAL_LAYERS, 0);
    int preloaded = 0;
    for (auto &pr : ranked) {
        int l = pr.first, e = pr.second;
        if (next_free[l] >= layer_slots_[l].size()) continue;
        if (map_[l * Q4_N_EXPERTS + e] >= 0) continue;
        int si = layer_slots_[l][next_free[l]++];
        Slot &s = slots_[si];
        s.layer = l;
        s.expert_id = e;
        s.freq = 4;
        s.last_tick = tick_;
        map_[l * Q4_N_EXPERTS + e] = si;
        const uint8_t *src = host_base_ + hdr.layers[l].file_offset + (size_t)e * hdr.layers[l].slot_bytes;
        cudaMemcpyAsync(d_arena_ + s.offset, src, s.bytes, cudaMemcpyHostToDevice, st);
        preloaded++;
    }
    for (int l = 0; l < Q4_TOTAL_LAYERS; ++l) {
        for (int e = 0; e < Q4_N_EXPERTS && next_free[l] < layer_slots_[l].size(); ++e) {
            if (map_[l * Q4_N_EXPERTS + e] >= 0) continue;
            int si = layer_slots_[l][next_free[l]++];
            Slot &s = slots_[si];
            s.layer = l;
            s.expert_id = e;
            s.freq = 1;
            s.last_tick = tick_;
            map_[l * Q4_N_EXPERTS + e] = si;
            const uint8_t *src = host_base_ + hdr.layers[l].file_offset + (size_t)e * hdr.layers[l].slot_bytes;
            cudaMemcpyAsync(d_arena_ + s.offset, src, s.bytes, cudaMemcpyHostToDevice, st);
            preloaded++;
        }
    }
    cudaStreamSynchronize(st);

    double avg_mib = slots_.empty() ? 0.0 : ((double)used_bytes_ / (double)slots_.size()) / (1024.0 * 1024.0);
    fprintf(stderr, "[leanlab cache] open_sized: %d slots (%.1f MiB VRAM, %.2f MiB/slot avg, %zu profile pairs, %d preloaded)\n",
            (int)slots_.size(), (double)used_bytes_ / (1024.0 * 1024.0), avg_mib, ranked.size(), preloaded);
    return true;
}

int ExpertCache::lookup_slot(int layer, int expert_id, bool touch) {
    if (layer < 0 || layer >= Q4_TOTAL_LAYERS || expert_id < 0 || expert_id >= Q4_N_EXPERTS) return -1;
    int si = map_[layer * Q4_N_EXPERTS + expert_id];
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
    int si = map_[layer * Q4_N_EXPERTS + expert_id];
    if (si < 0) return nullptr;
    return d_arena_ + slots_[si].offset + hdr_->layers[layer].gu_slot_bytes;
}

bool ExpertCache::admit_async(int layer, int expert_id, void *copy_stream) {
    if (!d_arena_ || layer < 0 || layer >= Q4_TOTAL_LAYERS || expert_id < 0 || expert_id >= Q4_N_EXPERTS) return false;
    const int key = layer * Q4_N_EXPERTS + expert_id;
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
    uint64_t best_tick = 0xffffffffffffffffULL;
    for (int si : ls) {
        const Slot &s = slots_[si];
        if (s.last_tick > 0 && s.last_tick + 1 >= tick_) continue;
        if (s.freq < best_freq || (s.freq == best_freq && s.last_tick < best_tick)) {
            best_freq = s.freq;
            best_tick = s.last_tick;
            best_si = si;
        }
    }
    if (best_si < 0 || slots_[best_si].bytes > STAGE_BYTES) return false;
    Slot &v = slots_[best_si];
    if (v.layer >= 0 && v.expert_id >= 0) {
        map_[v.layer * Q4_N_EXPERTS + v.expert_id] = -1;
    }
    v.layer = layer;
    v.expert_id = expert_id;
    v.freq = 2;
    v.last_tick = tick_;
    map_[key] = best_si;
    miss_cnt_[key] = 0;

    const uint8_t *src = host_base_ + hdr_->layers[layer].file_offset + (size_t)expert_id * hdr_->layers[layer].slot_bytes;
    memcpy(h_stage_[ss], src, v.bytes);
    cudaStream_t cst = copy_stream ? (cudaStream_t)copy_stream : (cudaStream_t)0;
    cudaMemcpyAsync(d_arena_ + v.offset, h_stage_[ss], v.bytes, cudaMemcpyHostToDevice, cst);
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
        for (auto &s : slots_) s.freq >>= 1;
    }
}

void ExpertCache::wait_admits(void *compute_stream) {
    if (ev_admit_ && admit_event_recorded_) {
        cudaStream_t st = compute_stream ? (cudaStream_t)compute_stream : (cudaStream_t)0;
        cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(ev_admit_), 0);
        admit_event_recorded_ = false;
    }
}

} // namespace leanlab
