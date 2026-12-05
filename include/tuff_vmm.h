#ifndef TUFF_VMM_H
#define TUFF_VMM_H

#include <cuda.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    CUdeviceptr                   base;
    size_t                        reserved;
    size_t                        gran;
    CUmemGenericAllocationHandle *h;            /* [reserved / gran], 0 = unmapped */
    size_t                        mapped_bytes;
} tuff_vrange_t;

int    tuff_vmm_available(void);
size_t tuff_vmm_granularity(void);
int    tuff_vrange_reserve(tuff_vrange_t *r, size_t bytes);
int    tuff_vrange_map_range(tuff_vrange_t *r, size_t off, size_t len);
void   tuff_vrange_unmap_range(tuff_vrange_t *r, size_t off, size_t len);
void   tuff_vrange_free(tuff_vrange_t *r);

static inline void *tuff_vrange_ptr(const tuff_vrange_t *r, size_t off) {
    return r && r->base ? (void *)((uintptr_t)r->base + off) : NULL;
}

#ifdef __cplusplus
}
#endif

#endif /* TUFF_VMM_H */
