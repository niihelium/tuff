#pragma once
#include <cstdlib>

namespace leanlab {
namespace runtime {

// Single registry for runtime TUFF_* switches. Keep the flag names and their
// defaults here (and parse them through env_on) so every model/kernel sees the
// same semantics: unset => default_on; set => atoi(value) != 0.
inline constexpr const char *kEnvSplitKAttn = "TUFF_SPLIT_K_ATTN"; // default ON
inline constexpr const char *kEnvFusedShexp = "TUFF_FUSED_SHEXP"; // default ON
inline constexpr const char *kEnvWideT      = "TUFF_WIDE_T";      // default OFF
inline constexpr const char *kEnvFusedGdn   = "TUFF_FUSED_GDN";   // reserved (default ON)

// Short aliases for call sites that only care about the flag kind.
inline constexpr const char *kSplitKAttn = kEnvSplitKAttn;
inline constexpr const char *kFusedShexp = kEnvFusedShexp;
inline constexpr const char *kWideT      = kEnvWideT;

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
