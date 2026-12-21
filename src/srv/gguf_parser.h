#ifndef GGUF_PARSER_H
#define GGUF_PARSER_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "ggml_types.h"

#define GGUF_MAGIC 0x46554747 // "GGUF" in little endian

typedef enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
} gguf_value_type_t;

typedef struct {
    char name[128];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type; // GGML type code (e.g. 0=F32, 8=Q8_0, 12=Q4_K, 14=Q6_K)
    uint64_t offset; // Byte offset relative to tensor_data_blob. For split models, tensor_data_blob
                     // aliases the first shard's mmap with a negative bias so blob+offset always
                     // resolves into the correct shard.
    uint32_t split_idx; // Index of the split file owning this tensor (0-based; 0 for unsplit models)
    uint64_t nelements; // Total number of elements
    size_t size_bytes; // Exact size in bytes
} gguf_tensor_info_t;

typedef struct {
    char key[128];
    uint32_t type;
    union {
        uint8_t u8;
        int8_t i8;
        uint16_t u16;
        int16_t i16;
        uint32_t u32;
        int32_t i32;
        float f32;
        uint64_t u64;
        int64_t i64;
        double f64;
        bool b;
        char str[256];
        struct {
            uint32_t item_type;
            uint64_t len;
            void *data;
        } arr;
    } val;
} gguf_kv_t;

typedef struct {
    int fd;
    size_t file_size;
    void *mmap_addr;

    // Split GGUF support (e.g. *-00001-of-00002.gguf). For split models every shard is mmapped;
    // shard 0's mapping backs tensor_data_blob (biased so tensor_data_blob + offset resolves into
    // the right shard) and split_* expose the rest. NULL / n_splits==1 for unsplit models.
    void **split_mmaps;        // [n_splits] shard mappings (split 0 == mmap_addr)
    int   *split_fds;          // open fd per shard (NULL for unsplit models)
    size_t *split_sizes;       // file size per shard in bytes
    const uint8_t **split_data_blobs; // [n_splits] tensor_data_blob per shard
    uint32_t n_splits;         // 1 for unsplit models

    uint32_t version;
    uint64_t n_tensors;
    uint64_t n_kv;
    
    gguf_kv_t *kv_pairs;
    gguf_tensor_info_t *tensors;
    const uint8_t *tensor_data_blob;
    uint32_t alignment;
} gguf_context_t;

// API functions (prefixed with tuff_gguf_ to prevent ELF collision with libggml.so)
gguf_context_t* tuff_gguf_parse_file(const char *filepath);
// Parse only shard 0's KV metadata/header (skips split shards and madvise WILLNEED/HUGEPAGE).
gguf_context_t* tuff_gguf_parse_kv_only(const char *filepath);
void tuff_gguf_warmup_memory(gguf_context_t *ctx);
const gguf_tensor_info_t* tuff_gguf_get_tensor(const gguf_context_t *ctx, const char *name);
static inline const uint8_t* tuff_gguf_tensor_data(const gguf_context_t *ctx, const gguf_tensor_info_t *info) {
    if (!ctx || !info) return NULL;
    if (ctx->split_data_blobs && info->split_idx < ctx->n_splits) {
        return ctx->split_data_blobs[info->split_idx] + info->offset;
    }
    return ctx->tensor_data_blob + info->offset;
}
const gguf_kv_t* tuff_gguf_get_kv(const gguf_context_t *ctx, const char *key);
uint32_t tuff_gguf_get_kv_u32(const gguf_context_t *ctx, const char *key, uint32_t default_val);
float tuff_gguf_get_kv_f32(const gguf_context_t *ctx, const char *key, float default_val);
void tuff_gguf_free(gguf_context_t *ctx);

#endif // GGUF_PARSER_H
