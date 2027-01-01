#pragma once
#include "dory2_kernels.cuh" // D2QuantOut, DevTensor

namespace leanlab {

// Int8-activation matrix kernels for Q4_K / Q5_K / Q6_K weights in their file (ggml AoS) layout.
// dory2_gemv_quant writes activations d_x [T, in_dim] FP32 to d_ws (dory2_gemv_ws_bytes(in_dim, T) bytes, 16-byte
// aligned); dory2_gemv then multiplies them: d_y [T, out_dim] FP32, W.dev 16-byte aligned.
// Launches kernels on s only (graph-capturable). y is bit-identical for every T.
size_t dory2_gemv_ws_bytes(int in_dim, int T);
void dory2_gemv_quant(const float *d_x, void *d_ws, int in_dim, int T, cudaStream_t s); // in_dim multiple of 32

// Where another kernel has to write its output for it to serve as d_ws.
D2QuantOut dory2_gemv_ws(void *d_ws, int in_dim, int T);

// false, and nothing launched: other qtype, or in_dim not a multiple of 256.
bool dory2_gemv(const DevTensor &W, const void *d_ws, float *d_y, int T, cudaStream_t s);
// n <= 4 matrices of one qtype and in_dim on the same activations, in one launch when T is small.
bool dory2_gemv(const DevTensor *const *W, int n, const void *d_ws, float *const *d_y, int T, cudaStream_t s);

} // namespace leanlab
