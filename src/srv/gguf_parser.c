#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "gguf_parser.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <assert.h>

static void tuff_madvise_hugepage(void *addr, size_t len) {
#ifdef MADV_HUGEPAGE
    if (addr && len > 0) (void)madvise(addr, len, MADV_HUGEPAGE);
#else
    (void)addr;
    (void)len;
#endif
}

static uint64_t parse_string(const uint8_t *data, size_t max_len, char *out, size_t out_max) {
    if (max_len < 8) return 0;
    uint64_t str_len = *(const uint64_t*)data;
    if (8 + str_len > max_len) {
        if (out && out_max > 0) out[0] = '\0';
        return 8;
    }
    if (out && out_max > 0) {
        size_t copy_len = str_len < (out_max - 1) ? str_len : (out_max - 1);
        memcpy(out, data + 8, copy_len);
        out[copy_len] = '\0';
    }
    return 8 + str_len;
}

// Like parse_string, but heap-allocates a buffer sized exactly to the string (no truncation).
// Used for GGUF string arrays such as tokenizer.ggml.tokens / .merges, where entries must not
// be silently truncated at an arbitrary fixed width.
static uint64_t parse_string_alloc(const uint8_t *data, size_t max_len, char **out) {
    if (max_len < 8) { *out = NULL; return 0; }
    uint64_t str_len = *(const uint64_t*)data;
    if (8 + str_len > max_len) {
        *out = (char*)calloc(1, 1);
        return 8;
    }
    char *s = (char*)malloc(str_len + 1);
    memcpy(s, data + 8, str_len);
    s[str_len] = '\0';
    *out = s;
    return 8 + str_len;
}

static const uint8_t* skip_kv_value(const uint8_t *curr, const uint8_t *end, uint32_t type) {
    switch (type) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return curr + 1;
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return curr + 2;
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return curr + 4;
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return curr + 8;
        case GGUF_TYPE_STRING: return curr + parse_string(curr, (size_t)(end - curr), NULL, 0);
        case GGUF_TYPE_ARRAY: {
            uint32_t arr_type = *(const uint32_t*)curr; curr += 4;
            uint64_t arr_len = *(const uint64_t*)curr; curr += 8;
            if (arr_type == GGUF_TYPE_STRING) {
                for (uint64_t a = 0; a < arr_len; ++a) {
                    curr += parse_string(curr, (size_t)(end - curr), NULL, 0);
                }
                return curr;
            }
            size_t esz = 0;
            switch (arr_type) {
                case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: esz = 1; break;
                case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: esz = 2; break;
                case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: esz = 4; break;
                case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: esz = 8; break;
                default: break;
            }
            return curr + arr_len * esz;
        }
        default: return curr + 4;
    }
}

static const uint8_t* parse_tensor_table(
    const uint8_t *curr, const uint8_t *ptr, size_t file_size,
    uint64_t n_tensors, uint32_t split_idx, gguf_tensor_info_t *out
) {
    for (uint64_t i = 0; i < n_tensors; ++i) {
        curr += parse_string(curr, file_size - (size_t)(curr - ptr), out[i].name, sizeof(out[i].name));
        out[i].n_dims = *(const uint32_t*)curr;
        curr += 4;
        out[i].dims[0] = 1; out[i].dims[1] = 1; out[i].dims[2] = 1; out[i].dims[3] = 1;
        out[i].nelements = 1;
        for (uint32_t d = 0; d < out[i].n_dims; ++d) {
            out[i].dims[d] = *(const uint64_t*)curr;
            out[i].nelements *= out[i].dims[d];
            curr += 8;
        }
        out[i].type = *(const uint32_t*)curr;
        curr += 4;
        out[i].offset = *(const uint64_t*)curr;
        curr += 8;
        out[i].split_idx = split_idx;
        out[i].size_bytes = ggml_row_size(out[i].type, out[i].nelements);
    }
    return curr;
}

// Parse the KV + tensor tables of an mmapped shard file. Returns 0 on success with *out_curr /
// *out_data_blob pointing past the tensor descriptors at the aligned tensor-data region.
// On failure returns -1 (no cleanup is performed; the caller tears down the context).
static int gguf_parse_shard(const uint8_t *ptr, size_t fsize, uint32_t alignment_hint,
                            gguf_context_t *ctx, uint32_t split_idx,
                            const uint8_t **out_curr, const uint8_t **out_data_blob) {
    if (fsize < 24) {
        fprintf(stderr, "[GGUF Parser Error] File too small to be a GGUF (%zu bytes)\n", fsize);
        return -1;
    }

    const uint8_t *curr = ptr;
    uint32_t magic = *(const uint32_t*)curr;
    curr += 4;

    if (magic != GGUF_MAGIC) {
        fprintf(stderr, "[GGUF Parser Error] Invalid magic: 0x%08X (expected 0x%08X)\n", magic, GGUF_MAGIC);
        return -1;
    }

    ctx->version = *(const uint32_t*)curr;
    curr += 4;
    ctx->n_tensors = *(const uint64_t*)curr;
    curr += 8;
    ctx->n_kv = *(const uint64_t*)curr;
    curr += 8;

    // Parse Key-Values
    if (ctx->n_kv > 0) {
        ctx->kv_pairs = (gguf_kv_t*)calloc(ctx->n_kv, sizeof(gguf_kv_t));
        if (!ctx->kv_pairs) return -1;
    }
    for (uint64_t i = 0; i < ctx->n_kv; ++i) {
        gguf_kv_t *kv = &ctx->kv_pairs[i];
        curr += parse_string(curr, fsize - (size_t)(curr - ptr), kv->key, sizeof(kv->key));
        kv->type = *(const uint32_t*)curr;
        curr += 4;

        switch (kv->type) {
            case GGUF_TYPE_UINT8:   kv->val.u8 = *curr; curr += 1; break;
            case GGUF_TYPE_INT8:    kv->val.i8 = *(const int8_t*)curr; curr += 1; break;
            case GGUF_TYPE_UINT16:  kv->val.u16 = *(const uint16_t*)curr; curr += 2; break;
            case GGUF_TYPE_INT16:   kv->val.i16 = *(const int16_t*)curr; curr += 2; break;
            case GGUF_TYPE_UINT32:  kv->val.u32 = *(const uint32_t*)curr; curr += 4; break;
            case GGUF_TYPE_INT32:   kv->val.i32 = *(const int32_t*)curr; curr += 4; break;
            case GGUF_TYPE_FLOAT32: kv->val.f32 = *(const float*)curr; curr += 4; break;
            case GGUF_TYPE_UINT64:  kv->val.u64 = *(const uint64_t*)curr; curr += 8; break;
            case GGUF_TYPE_INT64:   kv->val.i64 = *(const int64_t*)curr; curr += 8; break;
            case GGUF_TYPE_FLOAT64: kv->val.f64 = *(const double*)curr; curr += 8; break;
            case GGUF_TYPE_BOOL:    kv->val.b = (*curr != 0); curr += 1; break;
            case GGUF_TYPE_STRING:  curr += parse_string(curr, fsize - (curr - ptr), kv->val.str, sizeof(kv->val.str)); break;
            case GGUF_TYPE_ARRAY: {
                uint32_t arr_type = *(const uint32_t*)curr; curr += 4;
                uint64_t arr_len = *(const uint64_t*)curr; curr += 8;
                kv->val.arr.item_type = arr_type;
                kv->val.arr.len = arr_len;
                size_t esz = 0;
                switch (arr_type) {
                    case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: esz = 1; break;
                    case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: esz = 2; break;
                    case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: esz = 4; break;
                    case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: esz = 8; break;
                    default: break;
                }
                if (esz > 0) {
                    // Every fixed-size element type (bool / float / 64-bit arrays included: a
                    // DFlash2 drafter carries a bool sliding_window_pattern array; skipping it
                    // without advancing desynchronized the whole parse).
                    kv->val.arr.data = malloc(arr_len * esz > 0 ? arr_len * esz : 1);
                    memcpy(kv->val.arr.data, curr, arr_len * esz);
                    curr += arr_len * esz;
                } else if (arr_type == GGUF_TYPE_STRING) {
                    // Store the full string array (needed for tokenizer.ggml.tokens / .merges) —
                    // previously these were parsed and discarded into a throwaway buffer, which
                    // silently dropped the entire vocabulary and merge list.
                    char **strs = (arr_len > 0) ? (char**)malloc(arr_len * sizeof(char*)) : NULL;
                    for (uint64_t a = 0; a < arr_len; ++a) {
                        char *s = NULL;
                        curr += parse_string_alloc(curr, fsize - (curr - ptr), &s);
                        strs[a] = s;
                    }
                    kv->val.arr.data = strs;
                }
                break;
            }
            default:
                fprintf(stderr, "[GGUF Parser Warning] Unknown metadata type %u for key '%s'\n", kv->type, kv->key);
                curr += 4;
                break;
        }

        if (strcmp(kv->key, "general.alignment") == 0 && kv->type == GGUF_TYPE_UINT32) {
            ctx->alignment = kv->val.u32;
        }
    }

    // Parse tensor descriptors for this shard.
    if (ctx->n_tensors > 0) {
        ctx->tensors = (gguf_tensor_info_t*)realloc(ctx->tensors, ctx->n_tensors * sizeof(gguf_tensor_info_t));
        if (!ctx->tensors) return -1;
        curr = parse_tensor_table(curr, ptr, fsize, ctx->n_tensors, split_idx, ctx->tensors);
    }

    // Align the data blob pointer
    uintptr_t current_offset = (uintptr_t)(curr - ptr);
    uintptr_t alignment = ctx->alignment ? ctx->alignment : 32;
    uintptr_t padding = (alignment - (current_offset % alignment)) % alignment;
    if (out_curr) *out_curr = curr;
    if (out_data_blob) *out_data_blob = curr + padding;

    (void)alignment_hint;
    return 0;
}

static int tuff_lazy_engram_enabled(void) {
    // TUFF_PLE_IO=ram mirrors Strata's --ple-io ram: prefault the whole per-layer
    // embedding table (the second GGUF shard) into page cache during warmup.
    const char *pio = getenv("TUFF_PLE_IO");
    if (pio && strcmp(pio, "ram") == 0) return 0;
    const char *env = getenv("TUFF_LAZY_ENGRAM");
    return !(env && strcmp(env, "0") == 0);
}

gguf_context_t* tuff_gguf_parse_kv_only(const char *filepath) {
    if (!filepath) return NULL;
    int fd = open(filepath, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[GGUF Parser Error] Failed to open file %s\n", filepath);
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) < 0) {
        close(fd);
        return NULL;
    }
    void *addr = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED) {
        fprintf(stderr, "[GGUF Parser Error] Failed to mmap file %s\n", filepath);
        close(fd);
        return NULL;
    }
    gguf_context_t *ctx = (gguf_context_t*)calloc(1, sizeof(gguf_context_t));
    if (!ctx) { munmap(addr, st.st_size); close(fd); return NULL; }
    ctx->fd = fd;
    ctx->file_size = st.st_size;
    ctx->mmap_addr = addr;
    ctx->alignment = 32;

    const uint8_t *blob = NULL;
    if (gguf_parse_shard((const uint8_t*)addr, (size_t)st.st_size, ctx->alignment, ctx, 0, NULL, &blob) != 0) {
        tuff_gguf_free(ctx);
        return NULL;
    }
    ctx->tensor_data_blob = blob;
    return ctx;
}

gguf_context_t* tuff_gguf_parse_file(const char *filepath) {
    if (!filepath) return NULL;
    const int lazy_engram = tuff_lazy_engram_enabled();

    int fd = open(filepath, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[GGUF Parser Error] Failed to open file %s\n", filepath);
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) < 0) {
        close(fd);
        return NULL;
    }

    void *addr = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED) {
        fprintf(stderr, "[GGUF Parser Error] Failed to mmap file %s\n", filepath);
        close(fd);
        return NULL;
    }

    gguf_context_t *ctx = (gguf_context_t*)calloc(1, sizeof(gguf_context_t));
    if (!ctx) { munmap(addr, st.st_size); close(fd); return NULL; }
    ctx->fd = fd;
    ctx->file_size = st.st_size;
    ctx->mmap_addr = addr;
    ctx->alignment = 32; // Default GGUF alignment
    tuff_madvise_hugepage(ctx->mmap_addr, ctx->file_size);

    const uint8_t *ptr = (const uint8_t*)addr;

    // Advise kernel of random/sequential read pattern (skip when lazy_engram is on so
    // per_layer_token_embd is not prefaulted before tuff_gguf_warmup_memory).
    if (!lazy_engram) {
        madvise(addr, st.st_size, MADV_WILLNEED);
    }

    const uint8_t *blob = NULL;
    if (gguf_parse_shard(ptr, (size_t)st.st_size, ctx->alignment, ctx, 0, NULL, &blob) != 0) {
        tuff_gguf_free(ctx);
        return NULL;
    }
    ctx->tensor_data_blob = blob;

    // Detect split GGUF (either via split.count KV or -00001-of-NNNNN.gguf suffix).
    // NOTE: the split.count lookup must happen BEFORE the tensor table is consumed by any
    // consumer (the KV table is not stable until parsing completes, so this is the only
    // point at which split detection can influence which shards get mmapped).
    uint32_t n_splits = tuff_gguf_get_kv_u32(ctx, "split.count", 1);
    const char *split_tag = strstr(filepath, "-00001-of-");
    if (n_splits <= 1 && split_tag) {
        int parsed_n = atoi(split_tag + strlen("-00001-of-"));
        if (parsed_n > 1) n_splits = (uint32_t)parsed_n;
    }
    if (n_splits < 1) n_splits = 1;

    ctx->n_splits = n_splits;
    ctx->split_mmaps = (void**)calloc(n_splits, sizeof(void*));
    ctx->split_fds = (int*)calloc(n_splits, sizeof(int));
    ctx->split_sizes = (size_t*)calloc(n_splits, sizeof(size_t));
    ctx->split_data_blobs = (const uint8_t**)calloc(n_splits, sizeof(const uint8_t*));
    if (!ctx->split_mmaps || !ctx->split_fds || !ctx->split_sizes || !ctx->split_data_blobs) {
        tuff_gguf_free(ctx);
        return NULL;
    }
    ctx->split_mmaps[0] = ctx->mmap_addr;
    ctx->split_fds[0] = ctx->fd;
    ctx->split_sizes[0] = ctx->file_size;
    ctx->split_data_blobs[0] = ctx->tensor_data_blob;

    if (n_splits > 1 && split_tag) {
        size_t prefix_len = (size_t)(split_tag - filepath);
        const char *tail = split_tag + strlen("-00001"); // "-of-00002.gguf"
        uint64_t total_tensors = ctx->n_tensors;
        for (uint32_t s = 1; s < n_splits; ++s) {
            char shard_path[1024];
            snprintf(shard_path, sizeof(shard_path), "%.*s-%05u%s", (int)prefix_len, filepath, s + 1, tail);
            int sfd = open(shard_path, O_RDONLY);
            if (sfd < 0) {
                fprintf(stderr, "[GGUF Parser Error] Failed to open split shard %s\n", shard_path);
                ctx->split_fds[s] = -1;
                tuff_gguf_free(ctx);
                return NULL;
            }
            struct stat sst;
            if (fstat(sfd, &sst) < 0) {
                close(sfd);
                ctx->split_fds[s] = -1;
                tuff_gguf_free(ctx);
                return NULL;
            }
            void *saddr = mmap(NULL, sst.st_size, PROT_READ, MAP_SHARED, sfd, 0);
            if (saddr == MAP_FAILED) {
                close(sfd);
                ctx->split_fds[s] = -1;
                tuff_gguf_free(ctx);
                return NULL;
            }
            ctx->split_fds[s] = sfd;
            ctx->split_mmaps[s] = saddr;
            ctx->split_sizes[s] = (size_t)sst.st_size;
            tuff_madvise_hugepage(saddr, (size_t)sst.st_size);

            const uint8_t *sp = (const uint8_t*)saddr;
            if (!lazy_engram) {
                madvise(saddr, (size_t)sst.st_size, MADV_WILLNEED);
            }

            // Shard KV tables are redundant metadata (only general.alignment matters for
            // locating the tensor-data region); skip them rather than allocating a second
            // copy of e.g. the tokenizer string arrays. This also keeps ctx->n_kv pointing
            // at shard 0's table, which every consumer of tuff_gguf_get_kv expects.
            const uint8_t *sc = sp + 24;
            const uint8_t *send = sp + (size_t)sst.st_size;
            uint64_t sn_kv = 0, sn_tensors = 0;
            if (sst.st_size >= 24 && *(const uint32_t*)sp == GGUF_MAGIC) {
                sn_tensors = *(const uint64_t*)(sp + 8);
                sn_kv = *(const uint64_t*)(sp + 16);
            } else {
                fprintf(stderr, "[GGUF Parser Error] Invalid GGUF header in split shard %s\n", shard_path);
                tuff_gguf_free(ctx);
                return NULL;
            }
            uint32_t salign = ctx->alignment ? ctx->alignment : 32;
            for (uint64_t k = 0; k < sn_kv; ++k) {
                char key_buf[128];
                sc += parse_string(sc, (size_t)(send - sc), key_buf, sizeof(key_buf));
                uint32_t ktype = *(const uint32_t*)sc; sc += 4;
                if (strcmp(key_buf, "general.alignment") == 0 && ktype == GGUF_TYPE_UINT32) {
                    salign = *(const uint32_t*)sc;
                }
                sc = skip_kv_value(sc, send, ktype);
            }
            if (sn_tensors > 0) {
                uint64_t old_n = total_tensors;
                ctx->tensors = (gguf_tensor_info_t*)realloc(ctx->tensors, (old_n + sn_tensors) * sizeof(gguf_tensor_info_t));
                if (!ctx->tensors) { tuff_gguf_free(ctx); return NULL; }
                sc = parse_tensor_table(sc, sp, (size_t)sst.st_size, sn_tensors, s, ctx->tensors + old_n);
                total_tensors = old_n + sn_tensors;
            }
            ctx->n_tensors = total_tensors;
            uintptr_t soff = (uintptr_t)(sc - sp);
            uintptr_t spad = (salign - (soff % salign)) % salign;
            ctx->split_data_blobs[s] = sc + spad;
        }
    }

    // Every accessor resolves tensor data through split_data_blobs[split_idx]; route all of
    // them (shard 0 included) through that table so tuff_gguf_tensor_data is the single
    // source of truth and tensor_data_blob + offset is never used directly.
    if (ctx->n_splits > 0 && ctx->split_data_blobs[0]) {
        ctx->tensor_data_blob = ctx->split_data_blobs[0];
    }

    // Validate every tensor resolves inside its owning shard. Catches truncated shards,
    // wrong alignment assumptions, and split tables where a shard blob pointer is NULL
    // (e.g. split.count said N>1 but the filename carried no -00001-of- tag) BEFORE any
    // consumer starts doing host-side matmuls against unmapped memory.
    for (uint64_t i = 0; i < ctx->n_tensors; ++i) {
        gguf_tensor_info_t *ti = &ctx->tensors[i];
        uint32_t s = ti->split_idx < ctx->n_splits ? ti->split_idx : 0;
        const uint8_t *base = ctx->split_data_blobs ? ctx->split_data_blobs[s] : NULL;
        if (!base) {
            fprintf(stderr, "[GGUF Parser Error] Tensor '%s' on split %u has no data blob "
                            "(shard missing or unresolvable)\n", ti->name, ti->split_idx);
            tuff_gguf_free(ctx);
            return NULL;
        }
        const uint8_t *lo = (const uint8_t*)ctx->split_mmaps[s];
        const uint8_t *hi = lo + ctx->split_sizes[s];
        if ((const uint8_t*)base + ti->offset + ti->size_bytes > hi) {
            fprintf(stderr, "[GGUF Parser Error] Tensor '%s' (split %u, offset %llu, %zu bytes) "
                            "exceeds shard mapping bounds\n", ti->name, s,
                            (unsigned long long)ti->offset, ti->size_bytes);
            tuff_gguf_free(ctx);
            return NULL;
        }
    }

    return ctx;
}

static void warmup_range(const volatile char *p, size_t beg, size_t end, uint64_t *acc) {
    if (beg >= end) return;
    const size_t page_sz = 4096;
    const size_t len = end - beg;
    madvise((void *)(p + beg), len, MADV_SEQUENTIAL);
    for (size_t off = beg; off < end; off += page_sz) {
        *acc += (uint8_t)p[off];
    }
    *acc += (uint8_t)p[end - 1];
    madvise((void *)(p + beg), len, MADV_RANDOM);
}

// Iteration 11: warm every mmap'd byte of model weights into RAM before timed decode begins.
// Linux lazily faults mmap pages on first access. During token generation, missed-expert reads
// stall on disk I/O / page faults unless the pages are already hot in the page cache.
// Touching one byte per 4096-byte page forces the kernel to populate the page table.
// When TUFF_LAZY_ENGRAM != "0", skip touching pages inside per_layer_token_embd (only ~0.09%
// of its ~10.7 GiB rows are ever read) and advise that range with MADV_RANDOM instead.
void tuff_gguf_warmup_memory(gguf_context_t *ctx) {
    if (!ctx) return;
    const size_t page_sz = 4096;
    const int lazy_engram = tuff_lazy_engram_enabled();
    uint64_t acc = 0;
    uint32_t n_shards = (ctx->split_mmaps && ctx->n_splits > 0) ? ctx->n_splits : 1;
    for (uint32_t s = 0; s < n_shards; ++s) {
        const volatile char *p = (const volatile char *)(ctx->split_mmaps ? ctx->split_mmaps[s] : ctx->mmap_addr);
        size_t sz = ctx->split_sizes ? ctx->split_sizes[s] : ctx->file_size;
        if (!p || sz == 0) continue;

        if (lazy_engram && ctx->tensors) {
            const uint8_t *base = (const uint8_t *)p;
            const uint8_t *blob = (ctx->split_data_blobs && s < ctx->n_splits)
                                      ? ctx->split_data_blobs[s]
                                      : ctx->tensor_data_blob;
            size_t min_off = 0, max_off = 0;
            int has_skip = 0;
            if (blob) {
                for (uint64_t i = 0; i < ctx->n_tensors; ++i) {
                    const gguf_tensor_info_t *ti = &ctx->tensors[i];
                    uint32_t ts = (ctx->split_mmaps && ctx->n_splits > 0)
                                      ? (ti->split_idx < ctx->n_splits ? ti->split_idx : 0)
                                      : 0;
                    if (ts != s) continue;
                    if (!strstr(ti->name, "per_layer_token_embd")) continue;
                    const uint8_t *t_lo = blob + ti->offset;
                    const uint8_t *t_hi = t_lo + ti->size_bytes;
                    if (t_lo < base || t_hi > base + sz || t_lo >= t_hi) continue;
                    size_t off_lo = (size_t)(t_lo - base);
                    size_t off_hi = (size_t)(t_hi - base);
                    if (!has_skip) {
                        min_off = off_lo;
                        max_off = off_hi;
                        has_skip = 1;
                    } else {
                        if (off_lo < min_off) min_off = off_lo;
                        if (off_hi > max_off) max_off = off_hi;
                    }
                }
            }
            if (has_skip) {
                size_t skip_beg = (min_off + page_sz - 1) & ~(page_sz - 1);
                size_t skip_end = max_off & ~(page_sz - 1);
                if (skip_beg < skip_end && skip_end <= sz) {
                    warmup_range(p, 0, skip_beg, &acc);
                    madvise((void *)(p + skip_beg), skip_end - skip_beg, MADV_RANDOM);
                    warmup_range(p, skip_end, sz, &acc);
                    continue;
                }
            }
        }

        warmup_range(p, 0, sz, &acc);
    }
    (void)acc;
}

const gguf_tensor_info_t* tuff_gguf_get_tensor(const gguf_context_t *ctx, const char *name) {
    if (!ctx || !name) return NULL;
    for (uint64_t i = 0; i < ctx->n_tensors; ++i) {
        if (strcmp(ctx->tensors[i].name, name) == 0) {
            return &ctx->tensors[i];
        }
    }
    return NULL;
}

const gguf_kv_t* tuff_gguf_get_kv(const gguf_context_t *ctx, const char *key) {
    if (!ctx || !key) return NULL;
    for (uint64_t i = 0; i < ctx->n_kv; ++i) {
        if (strcmp(ctx->kv_pairs[i].key, key) == 0) {
            return &ctx->kv_pairs[i];
        }
    }
    return NULL;
}

uint32_t tuff_gguf_get_kv_u32(const gguf_context_t *ctx, const char *key, uint32_t default_val) {
    const gguf_kv_t *kv = tuff_gguf_get_kv(ctx, key);
    if (!kv) return default_val;
    if (kv->type == GGUF_TYPE_UINT32) return kv->val.u32;
    if (kv->type == GGUF_TYPE_INT32) return (uint32_t)kv->val.i32;
    if (kv->type == GGUF_TYPE_UINT64) return (uint32_t)kv->val.u64;
    if (kv->type == GGUF_TYPE_INT64) return (uint32_t)kv->val.i64;
    return default_val;
}

float tuff_gguf_get_kv_f32(const gguf_context_t *ctx, const char *key, float default_val) {
    const gguf_kv_t *kv = tuff_gguf_get_kv(ctx, key);
    if (!kv) return default_val;
    if (kv->type == GGUF_TYPE_FLOAT32) return kv->val.f32;
    if (kv->type == GGUF_TYPE_FLOAT64) return (float)kv->val.f64;
    return default_val;
}

void tuff_gguf_free(gguf_context_t *ctx) {
    if (!ctx) return;
    if (ctx->kv_pairs) {
        for (uint64_t i = 0; i < ctx->n_kv; ++i) {
            gguf_kv_t *kv = &ctx->kv_pairs[i];
            if (kv->type == GGUF_TYPE_ARRAY && kv->val.arr.data) {
                if (kv->val.arr.item_type == GGUF_TYPE_STRING) {
                    char **strs = (char**)kv->val.arr.data;
                    for (uint64_t a = 0; a < kv->val.arr.len; ++a) {
                        free(strs[a]);
                    }
                }
                free(kv->val.arr.data);
            }
        }
        free(ctx->kv_pairs);
    }
    if (ctx->tensors) free(ctx->tensors);
    // Split teardown must be robust to partially-allocated split metadata: parse failures
    // can free() the context after only some of split_mmaps/fds/sizes were calloc'd.
    if (ctx->split_mmaps || ctx->split_fds || ctx->split_sizes || ctx->split_data_blobs) {
        uint32_t ns = ctx->n_splits;
        for (uint32_t s = 0; s < ns; ++s) {
            if (ctx->split_mmaps && ctx->split_mmaps[s]) {
                size_t sz = (ctx->split_sizes && ctx->split_sizes[s]) ? ctx->split_sizes[s] : ctx->file_size;
                munmap(ctx->split_mmaps[s], sz);
            }
            if (ctx->split_fds && ctx->split_fds[s] >= 0) close(ctx->split_fds[s]);
        }
        free(ctx->split_mmaps);
        free(ctx->split_fds);
        free(ctx->split_sizes);
        free(ctx->split_data_blobs);
        if (ns == 0) {
            // Defensive: split arrays existed but n_splits never got set; fall back to the
            // unsplit fields in case they still hold the shard-0 mapping.
            if (ctx->mmap_addr) munmap(ctx->mmap_addr, ctx->file_size);
            if (ctx->fd >= 0) close(ctx->fd);
        }
    } else {
        if (ctx->mmap_addr) munmap(ctx->mmap_addr, ctx->file_size);
        if (ctx->fd >= 0) close(ctx->fd);
    }
    free(ctx);
}
