#pragma once
#include "dory2_format.h"
#include "kernels_sm86_dense.cuh" // DenseQ81Block
#include <cuda_runtime.h>

namespace leanlab {

// KV cache formats. F16 is stored unrotated; the others hold signed-WHT-128 rotated K, V as
// per-token rows of 8 head-rows, each {f16 scale[4], uint32 plane[4][bits]} (one scale per 32 values,
// plane p of a group holds bit p of its 32 codes).
enum class KvQuant { F16, INT8, K8V4, K5V3, K4V2 };
constexpr int D2_KV_DIM = D2_N_KV_HEADS * D2_HEAD_DIM; // 1024
constexpr int d2_kv_bits(KvQuant q, bool value) {
    switch (q) {
        case KvQuant::INT8: return 8;
        case KvQuant::K8V4: return value ? 4 : 8;
        case KvQuant::K5V3: return value ? 3 : 5;
        case KvQuant::K4V2: return value ? 2 : 4;
        default: return 16;
    }
}
constexpr size_t d2_kv_row_bytes(KvQuant q, bool value) { // one token of K (or V)
    const int b = d2_kv_bits(q, value);
    return b == 16 ? D2_KV_DIM * 2 : static_cast<size_t>(D2_N_KV_HEADS) * (8 + 16 * b);
}
static_assert(d2_kv_row_bytes(KvQuant::F16, false) + d2_kv_row_bytes(KvQuant::F16, true) == 4096, "f16");
static_assert(d2_kv_row_bytes(KvQuant::INT8, false) + d2_kv_row_bytes(KvQuant::INT8, true) == 2176, "int8");
static_assert(d2_kv_row_bytes(KvQuant::K8V4, false) + d2_kv_row_bytes(KvQuant::K8V4, true) == 1664, "k8v4");
static_assert(d2_kv_row_bytes(KvQuant::K5V3, false) + d2_kv_row_bytes(KvQuant::K5V3, true) == 1152, "k5v3");
static_assert(d2_kv_row_bytes(KvQuant::K4V2, false) + d2_kv_row_bytes(KvQuant::K4V2, true) == 896, "k4v2");

// Codebook per code width, picked by measured error on captured K/V (tuff-dory2 --selftest --kv-file):
// mid-rise levels are code - (2^b - 1) / 2, mid-tread levels code - 2^(b-1).
constexpr bool d2_mid_rise(int /*bits*/) { return true; }
// Clip factors tried per group of 32: step = factor * max|y| / largest level.
constexpr int D2_N_CLIP = 8;
constexpr float d2_clip(int i) { return 1.0f - 0.09f * i; }
// Fixed Rademacher sign applied before the WHT (same for every head).
constexpr float d2_wht_sign(int d) {
    return ((static_cast<uint32_t>(d + 1) * 2654435761u) >> 31) ? -1.0f : 1.0f;
}

// Attention partial results: rows of [part][T][head] x (128 value sums, max score, weight sum, pad).
constexpr int D2_ATTN_PART_ROWS = 512; // part * T never exceeds this
constexpr int D2_ATTN_PART_STRIDE = D2_HEAD_DIM + 4; // float4 loads: rows stay 16B aligned

// All activations are token-major FP32.

// out[t] = dequantized row ids[t] of a [n_vocab, D2_HIDDEN] table (QT_Q8_0 or QT_Q6_K). d_ids: [T].
void d2_embed(const void *d_table, uint32_t qtype, const int32_t *d_ids, float *d_out, int T, cudaStream_t s);
// r[t,i] = a[i]*x[t,i] + b[i] + c[i]*z[t,i]; null a/c mean 1, null b means 0, null z drops the last term.
struct D2Affine { const float *a = nullptr, *b = nullptr, *c = nullptr, *z = nullptr; };
// Where a kernel also writes the int8 form of its output: q8 (dense_quant_q8_1 format), or q and a (dory2_gemv
// activations), or nothing.
struct D2QuantOut { DenseQ81Block *q8 = nullptr; int8_t *q = nullptr; float2 *a = nullptr; };
// y = f(x (* silu(gate) if gate) / rms(group) * w), groups of `group` (D2_HIDDEN or D2_NORM_GROUP_DIM) channels of the
// n-wide rows.
void d2_group_norm(const float *x, const float *gate, const float *w, float *y, int n, int group, int T, cudaStream_t s,
                   const D2Affine &f = {}, const D2QuantOut &out = {});
// y = f(x)
void d2_affine(float *y, const float *x, const D2Affine &f, int n, int T, cudaStream_t s, const D2QuantOut &out = {});
// x = relu(x)^2
void d2_relu_sq(float *x, int n, int T, cudaStream_t s, const D2QuantOut &out = {});
// state += g[i] * sigmoid(p[t,i] + bias[i]) * (xr - state)
void d2_state_update(float *state, const float *xr, const float *p, const float *bias, const float *g,
                     int T, cudaStream_t s);
// GDP mixer between the input and output projections: causal depthwise conv (width 4) + SiLU over v [T,9216],
// k [T,1536], q [T,512], key/query L2 norm, then the recurrence.
// conv_w [11264][4]; hist [3*11264] and state [96][64][32] are carried across calls (zero = empty sequence);
// conv [T,11264] is scratch; a [T,96], b [T,3*96]; out [T,3072].
void d2_gdp_mixer(const float *v, const float *k, const float *q, const float *conv_w, float *hist, float *conv,
                  const float *a, const float *b, const float *A_log, const float *dt_bias, float *state, float *out,
                  int T, cudaStream_t s);
// x [n, 128] <- WHT(sign * x) / sqrt(128), or its inverse sign * WHT(x) / sqrt(128), in place.
void d2_wht(float *x, int n, bool inverse, cudaStream_t s);
// Store k, v [T, 1024] (rotated unless F16) at token position *d_past (device memory, so captured graphs can advance). K keeps the group norm, V is least squares.
void d2_kv_write(KvQuant kvq, const float *k, const float *v, void *kc, void *vc, const int *d_past, int T,
                 cudaStream_t s);
// out [n, 1024] = the first n cached rows, decoded (still rotated unless F16).
void d2_kv_decode(KvQuant kvq, bool value, const void *cache, int n, float *out, cudaStream_t s);
// Key partitions for n_keys = past + T: more blocks when there are few queries (decode), so more SMs work.
int d2_attn_parts(int n_keys, int T);
// Causal GQA over cache positions [0, *d_past + t], n_part = d2_attn_parts(*d_past + T, T). q, out: [T, 3072]; q rotated unless F16, out unrotated.
// part: D2_ATTN_PART_ROWS * D2_N_HEADS * D2_ATTN_PART_STRIDE floats of scratch.
void d2_attention(KvQuant kvq, const float *q, const void *kc, const void *vc, float *part, float *out,
                  const int *d_past, int n_part, int T, cudaStream_t s);

} // namespace leanlab
