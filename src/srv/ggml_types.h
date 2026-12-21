#ifndef GGML_TYPES_H
#define GGML_TYPES_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <assert.h>

// Works in both C11 (_Static_assert) and CUDA/nvcc's C++ (static_assert).
#if defined(__cplusplus)
#define GGML_STATIC_ASSERT(c, msg) static_assert(c, msg)
#else
#define GGML_STATIC_ASSERT(c, msg) _Static_assert(c, msg)
#endif

#define QK8_0 32
#define QK_K 256
#define K_SCALE_SIZE 12

typedef enum {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_BF16    = 30,
    GGML_TYPE_NVFP4   = 40,
    GGML_TYPE_Q1_0    = 41,
    GGML_TYPE_Q2_0    = 42,
    GGML_TYPE_COUNT
} ggml_type_t;

// block_q8_0: block size 32, 34 bytes
typedef struct {
    uint16_t d;         // fp16 delta
    int8_t   qs[QK8_0]; // 32 quantized values
} block_q8_0;
GGML_STATIC_ASSERT(sizeof(block_q8_0) == 34, "wrong q8_0 block size/padding");

// block_q4_K: block size 256, 144 bytes
typedef struct {
    uint16_t d;                    // fp16 super-block scale
    uint16_t dmin;                 // fp16 super-block min
    uint8_t  scales[K_SCALE_SIZE]; // 12-byte sub-block scale array
    uint8_t  qs[QK_K / 2];        // 128 bytes = 256 4-bit quants
} block_q4_K;
GGML_STATIC_ASSERT(sizeof(block_q4_K) == 144, "wrong q4_K block size/padding");

// block_q5_K: block size 256, 176 bytes
typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qh[QK_K / 8];
    uint8_t  qs[QK_K / 2];
} block_q5_K;
GGML_STATIC_ASSERT(sizeof(block_q5_K) == 176, "wrong q5_K block size/padding");

// block_q2_0: block size 64, 18 bytes (Strata Q2_0 layout, GSQ-RCO)
#define QK2_0 64
typedef struct {
    uint16_t d;              // fp16 delta
    uint8_t  qs[QK2_0 / 4];  // 16 bytes = 64 two-bit quants, 4 sequential values per byte
} block_q2_0;
GGML_STATIC_ASSERT(sizeof(block_q2_0) == 18, "wrong q2_0 block size/padding");

// block_q2_K: block size 256, 84 bytes
typedef struct {
    uint8_t  scales[QK_K / 16]; // 16 bytes: low nibble scale, high nibble min
    uint8_t  qs[QK_K / 4];      // 64 bytes = 256 two-bit quants
    uint16_t d;                 // fp16 super-block scale
    uint16_t dmin;              // fp16 super-block min
} block_q2_K;
GGML_STATIC_ASSERT(sizeof(block_q2_K) == 84, "wrong q2_K block size/padding");

// block_q3_K: block size 256, 110 bytes
typedef struct {
    uint8_t  hmask[QK_K / 8];   // 32 bytes: high bit of the 3-bit quant
    uint8_t  qs[QK_K / 4];      // 64 bytes: low 2 bits
    uint8_t  scales[12];        // 12 bytes: 16 packed 6-bit scales
    uint16_t d;                 // fp16 super-block scale
} block_q3_K;
GGML_STATIC_ASSERT(sizeof(block_q3_K) == 110, "wrong q3_K block size/padding");

#define QK_IQ4_NL 32
typedef struct {
    uint16_t d;
    uint8_t  qs[QK_IQ4_NL / 2];
} block_iq4_nl;
GGML_STATIC_ASSERT(sizeof(block_iq4_nl) == 18, "wrong iq4_nl block size/padding");

// block_q6_K: block size 256, 210 bytes
typedef struct {
    uint8_t  ql[QK_K / 2];      // 128 bytes = 256 lower 4 bits
    uint8_t  qh[QK_K / 4];      // 64 bytes = 256 upper 2 bits
    int8_t   scales[QK_K / 16]; // 16 bytes = scales
    uint16_t d;                // fp16 super-block scale
} block_q6_K;
GGML_STATIC_ASSERT(sizeof(block_q6_K) == 210, "wrong q6_K block size/padding");

#define QK_NVFP4 64
#define QK_NVFP4_SUB 16

typedef struct {
    uint8_t d[QK_NVFP4 / QK_NVFP4_SUB]; // 4 UE4M3 sub-block scales
    uint8_t qs[QK_NVFP4 / 2];           // 32 bytes = 64 packed 4-bit FP4 values
} block_nvfp4;
GGML_STATIC_ASSERT(sizeof(block_nvfp4) == 36, "wrong nvfp4 block size/padding");

typedef struct {
    const char *type_name;
    int32_t     block_size; // elements per block
    size_t      type_size;  // bytes per block
    bool        is_quantized;
} ggml_type_traits_t;

static inline const ggml_type_traits_t *ggml_get_type_traits(ggml_type_t type) {
    // Written with a switch (not C designated array initializers) so this header compiles
    // both as C11 and under nvcc's C++ pass (gpu.cu includes it via model.h).
    static const ggml_type_traits_t t_f32   = { "f32",   1,        sizeof(float),       false };
    static const ggml_type_traits_t t_f16   = { "f16",   1,        sizeof(uint16_t),    false };
    static const ggml_type_traits_t t_q8_0  = { "q8_0",  QK8_0,    sizeof(block_q8_0),  true  };
    static const ggml_type_traits_t t_q2_K  = { "q2_K",  QK_K,     sizeof(block_q2_K),  true  };
    static const ggml_type_traits_t t_q3_K  = { "q3_K",  QK_K,     sizeof(block_q3_K),  true  };
    static const ggml_type_traits_t t_q4_k   = { "q4_K",   QK_K,      sizeof(block_q4_K),   true  };
    static const ggml_type_traits_t t_q5_k   = { "q5_K",   QK_K,      sizeof(block_q5_K),   true  };
    static const ggml_type_traits_t t_q6_k   = { "q6_K",   QK_K,      sizeof(block_q6_K),   true  };
    static const ggml_type_traits_t t_iq4_nl = { "iq4_nl", QK_IQ4_NL, sizeof(block_iq4_nl), true  };
    static const ggml_type_traits_t t_i8    = { "i8",    1,        sizeof(int8_t),      false };
    static const ggml_type_traits_t t_i16   = { "i16",   1,        sizeof(int16_t),     false };
    static const ggml_type_traits_t t_i32   = { "i32",   1,        sizeof(int32_t),     false };
    static const ggml_type_traits_t t_i64   = { "i64",   1,        sizeof(int64_t),     false };
    static const ggml_type_traits_t t_bf16  = { "bf16",  1,        sizeof(uint16_t),    false };
    static const ggml_type_traits_t t_nvfp4 = { "nvfp4", QK_NVFP4, sizeof(block_nvfp4), true  };
    static const ggml_type_traits_t t_q2_0  = { "q2_0",  QK2_0,   sizeof(block_q2_0),  true  };

    switch (type) {
        case GGML_TYPE_F32:   return &t_f32;
        case GGML_TYPE_F16:   return &t_f16;
        case GGML_TYPE_Q8_0:  return &t_q8_0;
        case GGML_TYPE_Q2_K:  return &t_q2_K;
        case GGML_TYPE_Q3_K:  return &t_q3_K;
        case GGML_TYPE_Q4_K:   return &t_q4_k;
        case GGML_TYPE_Q5_K:   return &t_q5_k;
        case GGML_TYPE_Q6_K:   return &t_q6_k;
        case GGML_TYPE_IQ4_NL: return &t_iq4_nl;
        case GGML_TYPE_I8:    return &t_i8;
        case GGML_TYPE_I16:   return &t_i16;
        case GGML_TYPE_I32:   return &t_i32;
        case GGML_TYPE_I64:   return &t_i64;
        case GGML_TYPE_BF16:  return &t_bf16;
        case GGML_TYPE_NVFP4: return &t_nvfp4;
        case GGML_TYPE_Q2_0:  return &t_q2_0;
        default:              return NULL;
    }
}

static inline size_t ggml_row_size(ggml_type_t type, int64_t n_elements) {
    const ggml_type_traits_t *t = ggml_get_type_traits(type);
    if (!t) return 0;
    assert(n_elements % t->block_size == 0);
    return (size_t)(n_elements / t->block_size) * t->type_size;
}

#endif // GGML_TYPES_H
