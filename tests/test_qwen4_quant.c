// CPU parity tests for the GSQ-RCO quant types added for Qwen4 Q3_K:
//   Q2_0 (Strata layout, type 42), Q2_K (10), Q3_K (11).
// Compares dequantization against an independent scalar reference and the AVX2
// q8_K mat-vec row kernels against dequantized fp32 math.
#include "cpu_ops.h"
#include "ggml_types.h"
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int tuff_exact(void) { return 0; } // stub for cpu_ops.c

static uint32_t xs_state = 0x12345678u;
static uint32_t xs32(void) {
    uint32_t x = xs_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    xs_state = x;
    return x;
}
static float frand(void) { return ((int32_t)(xs32() & 0xffffu) - 32768) / 32768.0f; }
static uint16_t f2h(float f) {
    return (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
static float h2f(uint16_t h) { return _cvtsh_ss(h); }

// Independent scalar reference decoders (written directly from the GGML/Strata
// block layout descriptions; no call into cpu_ops.c).
static void ref_dequant(int type, const uint8_t *src, float *y, int n) {
    if (type == GGML_TYPE_Q2_0) {
        int nb = n / 64;
        for (int i = 0; i < nb; ++i) {
            const uint8_t *b = src + (size_t)i * 18;
            float d = h2f(*(const uint16_t *)b);
            for (int j = 0; j < 64; ++j) {
                int byte = j / 4, sh = (j % 4) * 2;
                int q = (b[2 + byte] >> sh) & 3;
                y[i * 64 + j] = ((float)q - 1.0f) * d;
            }
        }
    } else if (type == GGML_TYPE_Q2_K) {
        int nb = n / 256;
        int out = 0;
        for (int i = 0; i < nb; ++i) {
            const uint8_t *b = src + (size_t)i * 84;
            float d = h2f(*(const uint16_t *)(b + 80));
            float dmin = h2f(*(const uint16_t *)(b + 82));
            const uint8_t *q = b + 16;
            int is = 0;
            for (int half = 0; half < 2; ++half) {
                const uint8_t *qh = q + half * 32;
                for (int j = 0; j < 4; ++j) {
                    for (int l = 0; l < 32; ++l) {
                        uint8_t sc = b[is + (l >> 4)];
                        int qv = (qh[l] >> (2 * j)) & 3;
                        y[out++] = d * (sc & 15) * (float)qv - dmin * (sc >> 4);
                    }
                    is += 2;
                }
            }
        }
    } else if (type == GGML_TYPE_Q3_K) {
        int nb = n / 256;
        int out = 0;
        const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
        for (int i = 0; i < nb; ++i) {
            const uint8_t *b = src + (size_t)i * 110;
            float d = h2f(*(const uint16_t *)(b + 108));
            const uint8_t *hm = b;
            const uint8_t *qs = b + 32;
            uint32_t a[4] = {0,0,0,0};
            memcpy(a, b + 96, 12);
            uint32_t t = a[2];
            a[2] = ((a[0] >> 4) & km2) | (((t >> 4) & km1) << 4);
            a[3] = ((a[1] >> 4) & km2) | (((t >> 6) & km1) << 4);
            a[0] = (a[0] & km2) | (((t >> 0) & km1) << 4);
            a[1] = (a[1] & km2) | (((t >> 2) & km1) << 4);
            const int8_t *sc = (const int8_t *)a;
            uint8_t m = 1;
            for (int half = 0; half < 2; ++half) {
                const uint8_t *qh = qs + half * 32;
                for (int j = 0; j < 4; ++j) {
                    for (int l = 0; l < 32; ++l) {
                        int qv = ((qh[l] >> (2 * j)) & 3) - ((hm[l] & m) ? 0 : 4);
                        int sidx = half * 8 + j * 2 + (l >> 4);
                        y[out++] = d * (float)(sc[sidx] - 32) * (float)qv;
                    }
                    m = (uint8_t)(m << 1);
                }
            }
        }
    }
}

static void fill_blocks(int type, uint8_t *buf, int n_rows, int in_dim) {
    const ggml_type_traits_t *tr = ggml_get_type_traits((ggml_type_t)type);
    size_t rb = ggml_row_size((ggml_type_t)type, in_dim);
    int nb_blk = in_dim / tr->block_size;
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < nb_blk; ++b) {
            uint8_t *p = buf + (size_t)r * rb + (size_t)b * tr->type_size;
            for (size_t k = 0; k < tr->type_size; ++k) p[k] = (uint8_t)xs32();
            if (type == GGML_TYPE_Q2_0) {
                *(uint16_t *)(p + 0) = f2h(0.03f);
            } else if (type == GGML_TYPE_Q2_K) {
                *(uint16_t *)(p + 80) = f2h(0.02f);
                *(uint16_t *)(p + 82) = f2h(0.01f);
            } else if (type == GGML_TYPE_Q3_K) {
                *(uint16_t *)(p + 108) = f2h(0.005f);
            }
        }
    }
}

static int check_dequant(int type, const char *name) {
    const int rows = 4, in_dim = 512;
    size_t rb = ggml_row_size((ggml_type_t)type, in_dim);
    uint8_t *buf = (uint8_t *)malloc(rb * rows);
    float *got = (float *)malloc(sizeof(float) * rows * in_dim);
    float *ref = (float *)malloc(sizeof(float) * rows * in_dim);
    fill_blocks(type, buf, rows, in_dim);
    for (int r = 0; r < rows; ++r) {
        dequantize_row((ggml_type_t)type, buf + (size_t)r * rb, got + (size_t)r * in_dim, in_dim);
        ref_dequant(type, buf + (size_t)r * rb, ref + (size_t)r * in_dim, in_dim);
    }
    int bad = 0;
    for (int i = 0; i < rows * in_dim; ++i) {
        if (fabsf(got[i] - ref[i]) > 1e-5f * fmaxf(1.0f, fabsf(ref[i]))) {
            if (bad < 3) printf("  [%s] dequant mismatch i=%d got=%g ref=%g\n", name, i, got[i], ref[i]);
            bad++;
        }
    }
    free(buf); free(got); free(ref);
    printf("[qwen4-quant-test] %s dequant: %s (%d mismatches)\n", name, bad ? "FAIL" : "PASS", bad);
    return bad;
}

static int check_q8k_dot(int type, const char *name) {
    const int rows = 8, in_dim = 512;
    size_t rb = ggml_row_size((ggml_type_t)type, in_dim);
    uint8_t *buf = (uint8_t *)malloc(rb * rows);
    fill_blocks(type, buf, rows, in_dim);
    float *x = (float *)malloc(sizeof(float) * in_dim);
    for (int i = 0; i < in_dim; ++i) x[i] = 0.4f * frand();
    block_q8_K *q8 = (block_q8_K *)malloc(q8_K_row_bytes(in_dim));
    quantize_row_q8_K(x, q8, in_dim);
    float *refx = (float *)malloc(sizeof(float) * in_dim);
    for (int b = 0; b < in_dim / 256; ++b) {
        for (int j = 0; j < 256; ++j) refx[b * 256 + j] = q8[b].d * (float)q8[b].qs[j];
    }
    float got1[8], got2[8], got3[8], ref[8];
    float wf[512];
    for (int r = 0; r < rows; ++r) {
        dequantize_row((ggml_type_t)type, buf + (size_t)r * rb, wf, in_dim);
        double s = 0.0;
        for (int i = 0; i < in_dim; ++i) s += (double)wf[i] * (double)refx[i];
        ref[r] = (float)s;
    }
    expert_mat_vec_cpu_rows(got1, buf, (ggml_type_t)type, in_dim, rows, q8, 0, rows);
    // dual rows path
    expert_mat_vec_cpu_dual_rows(got2, got3, buf, (ggml_type_t)type, in_dim, rows, q8, q8, 0, rows);
    // multi4 path (requires ncols 2..4)
    float *dst_ptrs[3] = { got1, got2, got3 };
    const block_q8_K *yptrs[3] = { q8, q8, q8 };
    float got4[8], got5[8], got6[8];
    float *dst4[4] = { got4, got5, got6, got4 };
    const block_q8_K *y4[4] = { q8, q8, q8, q8 };
    expert_mat_vec_cpu_multi_rows(dst4, buf, (ggml_type_t)type, in_dim, rows, y4, 3, 0, rows);
    (void)dst_ptrs; (void)yptrs;
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        float tol = 2e-2f * fmaxf(1.0f, fabsf(ref[r]));
        if (fabsf(got1[r] - ref[r]) > tol ||
            fabsf(got2[r] - ref[r]) > tol || fabsf(got3[r] - ref[r]) > tol ||
            fabsf(got4[r] - ref[r]) > tol || fabsf(got5[r] - ref[r]) > tol ||
            fabsf(got6[r] - ref[r]) > tol) {
            if (bad < 4)
                printf("  [%s] dot mismatch r=%d ref=%g rows0=%g dual=%g multi=%g\n",
                       name, r, ref[r], got1[r], got2[r], got4[r]);
            bad++;
        }
    }
    free(buf); free(x); free(q8); free(refx);
    printf("[qwen4-quant-test] %s q8_K dot (rows/dual/multi4): %s (%d mismatches)\n",
           name, bad ? "FAIL" : "PASS", bad);
    return bad;
}

static int check_special_values(void) {
    // Q2_0 hand-coded block: d=1.0, qs[0]=0xE4 -> codes [0,1,2,3] -> [-1,0,1,2].
    uint8_t blk[18] = {0};
    uint16_t one = f2h(1.0f);
    memcpy(blk, &one, 2);
    blk[2] = 0xE4;
    float out[64];
    dequantize_q2_0((const block_q2_0 *)blk, out, 64);
    int bad = 0;
    const float want[4] = { -1.0f, 0.0f, 1.0f, 2.0f };
    for (int i = 0; i < 4; ++i) if (out[i] != want[i]) bad++;
    printf("[qwen4-quant-test] Q2_0 hand-coded block: %s\n", bad ? "FAIL" : "PASS");
    return bad;
}

int main(void) {
    int bad = 0;
    bad += check_special_values();
    bad += check_dequant(GGML_TYPE_Q2_0, "Q2_0");
    bad += check_dequant(GGML_TYPE_Q2_K, "Q2_K");
    bad += check_dequant(GGML_TYPE_Q3_K, "Q3_K");
    bad += check_q8k_dot(GGML_TYPE_Q2_0, "Q2_0");
    bad += check_q8k_dot(GGML_TYPE_Q2_K, "Q2_K");
    bad += check_q8k_dot(GGML_TYPE_Q3_K, "Q3_K");
    printf("[qwen4-quant-test] %s\n", bad ? "OVERALL FAIL" : "OVERALL PASS");
    return bad ? 1 : 0;
}
