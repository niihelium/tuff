#include "inkling2_kvq.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void cpu_wht128(float *x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = INKLING2_INV_SQRT128;
    for (int i = 0; i < 128; ++i) x[i] *= inv;
}

__global__ void test_wht_kernel(const float *in, float *out_strided, float *out_f4, float *out_rt) {
    const int lane = threadIdx.x & 31;
    // Strided test + roundtrip
    float a0 = in[lane + 0], a1 = in[lane + 32], a2 = in[lane + 64], a3 = in[lane + 96];
    wht128_warp_strided(a0, a1, a2, a3);
    out_strided[lane + 0]  = a0;
    out_strided[lane + 32] = a1;
    out_strided[lane + 64] = a2;
    out_strided[lane + 96] = a3;
    wht128_warp_strided(a0, a1, a2, a3);
    out_rt[lane + 0]  = a0;
    out_rt[lane + 32] = a1;
    out_rt[lane + 64] = a2;
    out_rt[lane + 96] = a3;

    // f4 test
    float x0 = in[lane * 4 + 0], x1 = in[lane * 4 + 1], x2 = in[lane * 4 + 2], x3 = in[lane * 4 + 3];
    wht128_warp_f4(x0, x1, x2, x3);
    out_f4[lane * 4 + 0] = x0;
    out_f4[lane * 4 + 1] = x1;
    out_f4[lane * 4 + 2] = x2;
    out_f4[lane * 4 + 3] = x3;
}

template <int KVF>
__global__ void test_kvq_attn_kernel(
        const float *q, const float *k, const float *v, int n_kv,
        int8_t *k_data, __half *k_sc, uint8_t *v_data, __half *v_sc,
        float *out) {
    const int lane = threadIdx.x & 31;
    // Write all n_kv tokens
    for (int t = 0; t < n_kv; ++t) {
        const float *kt = k + t * 128;
        const float *vt = v + t * 128;
        float k0 = kt[lane * 4 + 0], k1 = kt[lane * 4 + 1], k2 = kt[lane * 4 + 2], k3 = kt[lane * 4 + 3];
        float v0 = vt[lane * 4 + 0], v1 = vt[lane * 4 + 1], v2 = vt[lane * 4 + 2], v3 = vt[lane * 4 + 3];
        wht128_warp_f4(k0, k1, k2, k3);
        wht128_warp_f4(v0, v1, v2, v3);
        kvq_write_q8_f4(k_data + t * 128, k_sc + t, k0, k1, k2, k3);
        if constexpr (KVF == INKLING2_KV_Q8) {
            kvq_write_q8_f4((int8_t *)v_data + t * 128, v_sc + t, v0, v1, v2, v3);
        } else {
            kvq_write_q4_f4(v_data + t * 64, v_sc + t * 4, v0, v1, v2, v3);
        }
    }
    __syncwarp();

    float q0 = q[lane * 4 + 0], q1 = q[lane * 4 + 1], q2 = q[lane * 4 + 2], q3 = q[lane * 4 + 3];
    wht128_warp_f4(q0, q1, q2, q3);

    float m = -INFINITY, l = 0.0f;
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    const float inv_sq = 1.0f / sqrtf(128.0f);
    for (int t = 0; t < n_kv; ++t) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        kvq_read_q8_f4(k_data + t * 128, k_sc + t, k0, k1, k2, k3);
        if constexpr (KVF == INKLING2_KV_Q8) {
            kvq_read_q8_f4((const int8_t *)v_data + t * 128, v_sc + t, v0, v1, v2, v3);
        } else {
            kvq_read_q4_f4(v_data + t * 64, v_sc + t * 4, v0, v1, v2, v3);
        }
        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, mask);
        float sc = dot * inv_sq;
        float mn = fmaxf(m, sc);
        float al = (l > 0.0f) ? expf(m - mn) : 0.0f;
        float bt = expf(sc - mn);
        l = l * al + bt;
        o0 = o0 * al + bt * v0;
        o1 = o1 * al + bt * v1;
        o2 = o2 * al + bt * v2;
        o3 = o3 * al + bt * v3;
        m = mn;
    }
    o0 /= l; o1 /= l; o2 /= l; o3 /= l;
    wht128_warp_f4(o0, o1, o2, o3);
    out[lane * 4 + 0] = o0;
    out[lane * 4 + 1] = o1;
    out[lane * 4 + 2] = o2;
    out[lane * 4 + 3] = o3;
}

int main(void) {
    srand(42);
    float h_in[128], h_cpu[128];
    for (int i = 0; i < 128; ++i) {
        h_in[i]  = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
        h_cpu[i] = h_in[i];
    }
    // Inject an outlier like real LLM activations
    h_in[7]  = 14.5f;  h_cpu[7]  = 14.5f;
    h_in[93] = -11.2f; h_cpu[93] = -11.2f;
    cpu_wht128(h_cpu);

    float *d_in, *d_s, *d_f4, *d_rt;
    cudaMalloc(&d_in, 128 * sizeof(float));
    cudaMalloc(&d_s,  128 * sizeof(float));
    cudaMalloc(&d_f4, 128 * sizeof(float));
    cudaMalloc(&d_rt, 128 * sizeof(float));
    cudaMemcpy(d_in, h_in, 128 * sizeof(float), cudaMemcpyHostToDevice);
    test_wht_kernel<<<1, 32>>>(d_in, d_s, d_f4, d_rt);
    cudaDeviceSynchronize();

    float h_s[128], h_f4[128], h_rt[128];
    cudaMemcpy(h_s,  d_s,  128 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_f4, d_f4, 128 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_rt, d_rt, 128 * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err_s = 0, max_err_f4 = 0, max_err_rt = 0;
    for (int i = 0; i < 128; ++i) {
        max_err_s  = fmaxf(max_err_s,  fabsf(h_s[i]  - h_cpu[i]));
        max_err_f4 = fmaxf(max_err_f4, fabsf(h_f4[i] - h_cpu[i]));
        max_err_rt = fmaxf(max_err_rt, fabsf(h_rt[i] - h_in[i]));
    }
    printf("WHT max_err_strided=%.2e max_err_f4=%.2e max_err_roundtrip=%.2e\n",
           max_err_s, max_err_f4, max_err_rt);
    if (max_err_s > 1e-5f || max_err_f4 > 1e-5f || max_err_rt > 1e-5f) {
        fprintf(stderr, "FAIL: WHT error too high\n");
        return 1;
    }

    const int n_kv = 32;
    float *h_q = (float *)malloc(128 * sizeof(float));
    float *h_k = (float *)malloc(n_kv * 128 * sizeof(float));
    float *h_v = (float *)malloc(n_kv * 128 * sizeof(float));
    for (int i = 0; i < 128; ++i) h_q[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    for (int i = 0; i < n_kv * 128; ++i) {
        h_k[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
        h_v[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }

    // CPU FP32 reference attention
    double ref[128] = {0}, l_ref = 0.0, m_ref = -1e30;
    double scores[32];
    for (int t = 0; t < n_kv; ++t) {
        double d = 0;
        for (int i = 0; i < 128; ++i) d += (double)h_q[i] * (double)h_k[t * 128 + i];
        scores[t] = d / sqrt(128.0);
        if (scores[t] > m_ref) m_ref = scores[t];
    }
    for (int t = 0; t < n_kv; ++t) {
        double w = exp(scores[t] - m_ref);
        l_ref += w;
        for (int i = 0; i < 128; ++i) ref[i] += w * (double)h_v[t * 128 + i];
    }
    double ref_norm = 0.0;
    for (int i = 0; i < 128; ++i) { ref[i] /= l_ref; ref_norm += ref[i] * ref[i]; }
    ref_norm = sqrt(ref_norm);

    float *d_q, *d_k, *d_v, *d_out;
    int8_t *d_kd; uint8_t *d_vd; __half *d_ks, *d_vs;
    cudaMalloc(&d_q, 128 * sizeof(float));
    cudaMalloc(&d_k, n_kv * 128 * sizeof(float));
    cudaMalloc(&d_v, n_kv * 128 * sizeof(float));
    cudaMalloc(&d_out, 128 * sizeof(float));
    cudaMalloc(&d_kd, n_kv * 128);
    cudaMalloc(&d_vd, n_kv * 128);
    cudaMalloc(&d_ks, n_kv * sizeof(__half));
    cudaMalloc(&d_vs, n_kv * 4 * sizeof(__half));
    cudaMemcpy(d_q, h_q, 128 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k, n_kv * 128 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v, n_kv * 128 * sizeof(float), cudaMemcpyHostToDevice);

    float h_out[128];
    test_kvq_attn_kernel<INKLING2_KV_Q8><<<1, 32>>>(d_q, d_k, d_v, n_kv, d_kd, d_ks, d_vd, d_vs, d_out);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, 128 * sizeof(float), cudaMemcpyDeviceToHost);
    double err_q8 = 0.0;
    for (int i = 0; i < 128; ++i) { double d = h_out[i] - ref[i]; err_q8 += d * d; }
    double rel_q8 = sqrt(err_q8) / ref_norm;

    test_kvq_attn_kernel<INKLING2_KV_K8V4><<<1, 32>>>(d_q, d_k, d_v, n_kv, d_kd, d_ks, d_vd, d_vs, d_out);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, 128 * sizeof(float), cudaMemcpyDeviceToHost);
    double err_k8v4 = 0.0;
    for (int i = 0; i < 128; ++i) { double d = h_out[i] - ref[i]; err_k8v4 += d * d; }
    double rel_k8v4 = sqrt(err_k8v4) / ref_norm;

    printf("Attn relative L2 error vs FP32: q8=%.4f k8v4=%.4f\n", rel_q8, rel_k8v4);
    if (rel_q8 > 1e-2 || rel_k8v4 > 0.15) {
        fprintf(stderr, "FAIL: relative error exceeded threshold\n");
        return 1;
    }

    cudaFree(d_in); cudaFree(d_s); cudaFree(d_f4); cudaFree(d_rt);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
    cudaFree(d_kd); cudaFree(d_vd); cudaFree(d_ks); cudaFree(d_vs);
    free(h_q); free(h_k); free(h_v);
    printf("PASS: test_inkling2_kvq\n");
    return 0;
}
