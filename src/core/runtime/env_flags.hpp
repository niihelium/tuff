#pragma once
#include <cstdlib>

namespace leanlab {
namespace runtime {

// Single registry for runtime TUFF_* switches. Keep the flag names and their
// defaults here (and parse them through env_on) so every model/kernel sees the
// same semantics: unset => default_on; set => atoi(value) != 0.
inline constexpr const char *kEnvSplitKAttn = "TUFF_SPLIT_K_ATTN"; // default ON
inline constexpr const char *kEnvFusedShexp = "TUFF_FUSED_SHEXP"; // default ON
inline constexpr const char *kEnvWideT      = "TUFF_WIDE_T";      // default ON (T >= 5: one weight pass per up to 8/12 tokens, bit-identical)
inline constexpr const char *kEnvFusedGdn   = "TUFF_FUSED_GDN";   // reserved (default ON)
inline constexpr const char *kEnvOpt4Aff    = "TUFF_OPT4_AFF";    // default ON (+13.6% prefill, +13.9% agg DEC)
inline constexpr const char *kEnvAdmitOverlap = "TUFF_ADMIT_OVERLAP"; // default OFF (opt-in for synergy tests)
inline constexpr const char *kEnvStrpScores = "TUFF_STRP_SCORES"; // default OFF (opt-in for synergy tests)
inline constexpr const char *kEnvZen3Kq    = "TUFF_ZEN3_KQ";      // default ON (Zen 3 multi-token Q2_K/Q3_K)
inline constexpr const char *kEnvZen3Q45k  = "TUFF_ZEN3_Q45K";    // default ON (Zen 3 short-batch Q4_K/Q5_K expert rows)
inline constexpr const char *kEnvZen3Iq    = "TUFF_ZEN3_IQ";      // default ON (Zen 3 multi-token/prefill IQ3_S/IQ4_XS)
inline constexpr const char *kEnvOpt8CpuSpin = "TUFF_OPT8_CPU_SPIN"; // default ON (Opt 8 CPU worker spin + AVX2 q8_K quant)
inline constexpr const char *kEnvCpuSpinMs = "TUFF_CPU_SPIN_MS";    // default 2 ms (Opt 8 worker spin window)
inline constexpr const char *kEnvCpuPoolV2 = "TUFF_CPU_POOL_V2";   // default OFF (decode misses: chunks sized to the miss count, any-order down, no lock while workers spin; bit-identical, faster at 1 and 3 misses only, +0% on the suite)
inline constexpr const char *kEnvOpt9Cache = "TUFF_OPT9_CACHE";    // default ON (Opt 9 cache policy)
inline constexpr const char *kEnvIter1Nosync = "TUFF_ITER1_NOSYNC"; // default ON (skip stream sync in commit_verify)
inline constexpr const char *kEnvIter2DnQ4k = "TUFF_ITER2_DN_Q4K"; // default ON (Q4_K down, Q8_1 act: vector loads, chunks of 8 for T>4)
inline constexpr const char *kEnvIter3CpuQ4k = "TUFF_ITER3_CPU_Q4K"; // default ON (CPU Q4_K: nt=1 down path, unsplit T<=8, unpack-once prefill tile; off if TUFF_ZEN3_Q45K=0)
inline constexpr const char *kEnvIter4Q6k = "TUFF_ITER4_Q6K"; // default ON (Q6_K head, Q8_1 act, T=2..8: int4 smem layout, one weight pass)
inline constexpr const char *kEnvMtpCatchup = "TUFF_MTP_CATCHUP"; // default ON (+4.3 pp acc, +1.8% agg DEC 4/4 pairs, T=1 exact; cross-window greedy shifts as with --spec)
inline constexpr const char *kEnvPrecapture = "TUFF_PRECAPTURE"; // default ON (capture verify graphs at init)
inline constexpr const char *kEnvMtpSlotQuota = "TUFF_MTP_SLOT_QUOTA"; // default 0 (min cache slots for the unpinned MTP layer, Opt 9 only)
inline constexpr const char *kEnvLmPrefill = "TUFF_LM_PREFILL"; // default ON (layer-major prefill, GPU streaming of missed experts; 1.47x UD3.5 / 1.25x Q3_K)
inline constexpr const char *kEnvPfDenseFast = "TUFF_PF_DENSE_FAST"; // default ON (prefill: int8 tensor-core Q8_0 GEMM, tiled F32/BF16/Q4_K GEMM)
inline constexpr const char *kEnvPfMoeBigtile = "TUFF_PF_MOE_BIGTILE"; // default ON (prefill: int8 tensor-core expert kernels, 32-token tiles)
inline constexpr const char *kEnvPfQsaFast = "TUFF_PF_QSA_FAST"; // default ON (prefill attention: each K/V cell read once per 8 query heads)
inline constexpr const char *kEnvPfGdnFast = "TUFF_PF_GDN_FAST"; // default ON (prefill GDN state scan: 4 tokens per step)
inline constexpr const char *kEnvPfQ80Pipe = "TUFF_PF_Q80_PIPE"; // default ON (prefill Q8_0 GEMM: next 4 blocks load by cp.async while the current ones compute, bit-identical; needs TUFF_PF_DENSE_FAST)
inline constexpr const char *kEnvPfGdnChunk = "TUFF_PF_GDN_CHUNK"; // default ON (prefill GDN state scan: 16 tokens per step, FP32, summation order only; needs TUFF_PF_GDN_FAST)
inline constexpr const char *kEnvQsaRows = "TUFF_QSA_ROWS"; // default ON (T >= 2: each pooled indexer key read once per 4 or 8 queries, bit-identical)
inline constexpr const char *kEnvLmSuperChunk = "TUFF_LM_SUPER_CHUNK"; // default 4096 tokens (clamped to 512..8192)
inline constexpr const char *kEnvLmRingSlots = "TUFF_LM_RING_SLOTS"; // default 96 experts with TUFF_LM_EARLY_DMA, else 32 (clamped to 16..128, multiple of 8)
inline constexpr const char *kEnvLmEarlyDma = "TUFF_LM_EARLY_DMA"; // default ON (layer-major prefill: upload missed experts as each sub-chunk's router reveals them)
inline constexpr const char *kEnvPinnedArena = "TUFF_PINNED_ARENA"; // default OFF (load experts_gpu.q4p into page-locked RAM: uploads DMA straight from it)
inline constexpr const char *kEnvPfCpuShare = "TUFF_PF_CPU_SHARE"; // default ON (layer-major prefill of short prompts: rarely used missed experts run on the CPU)
inline constexpr const char *kEnvPfCpuMaxCnt = "TUFF_PF_CPU_MAX_CNT"; // default 12 (an expert serving at most this many tokens of the super-chunk may go to the CPU)
inline constexpr const char *kEnvPfCpuMaxPrompt = "TUFF_PF_CPU_MAX_PROMPT"; // default 2048 (longest prompt that uses TUFF_PF_CPU_SHARE)
inline constexpr const char *kEnvDflash2 = "TUFF_DFLASH2"; // default unset (0: ignore --draft-model; else the DFlash-2 pack to use when --draft-model is absent)

// Short aliases for call sites that only care about the flag kind.
inline constexpr const char *kSplitKAttn = kEnvSplitKAttn;
inline constexpr const char *kFusedShexp = kEnvFusedShexp;
inline constexpr const char *kWideT      = kEnvWideT;
inline constexpr const char *kOpt4Aff    = kEnvOpt4Aff;
inline constexpr const char *kAdmitOverlap = kEnvAdmitOverlap;
inline constexpr const char *kStrpScores = kEnvStrpScores;
inline constexpr const char *kZen3Kq    = kEnvZen3Kq;
inline constexpr const char *kZen3Q45k  = kEnvZen3Q45k;
inline constexpr const char *kZen3Iq    = kEnvZen3Iq;
inline constexpr const char *kOpt8CpuSpin = kEnvOpt8CpuSpin;
inline constexpr const char *kOpt9Cache = kEnvOpt9Cache;

inline bool env_on(const char *name, bool default_on = true) {
    if (!name) return default_on;
    const char *e = std::getenv(name);
    if (!e) return default_on;
    return std::atoi(e) != 0;
}

inline bool env_enabled(const char *name, bool default_on = true) {
    return env_on(name, default_on);
}

inline int env_int(const char *name, int default_value) {
    if (!name) return default_value;
    const char *e = std::getenv(name);
    return e ? std::atoi(e) : default_value;
}

} // namespace runtime

using runtime::env_enabled;
using runtime::env_int;
using runtime::env_on;

} // namespace leanlab
