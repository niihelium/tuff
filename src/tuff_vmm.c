#include "tuff_vmm.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int    g_vmm_checked = 0;
static int    g_vmm_avail   = 0;
static size_t g_vmm_gran    = 0;
static CUdevice g_vmm_dev   = 0;

static void vmm_probe_once(void) {
    if (g_vmm_checked) return;
    g_vmm_checked = 1;

    const char *env = getenv("TUFF_VMM");
    if (env && env[0] == '0' && env[1] == '\0') {
        g_vmm_avail = 0;
        return;
    }

    /* Ensure CUDA runtime primary context exists before driver calls. */
    cudaError_t ce = cudaFree(0);
    if (ce != cudaSuccess) {
        (void)cudaGetLastError();
        g_vmm_avail = 0;
        return;
    }

    CUdevice dev = 0;
    if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) {
        g_vmm_avail = 0;
        return;
    }

    int supported = 0;
    if (cuDeviceGetAttribute(&supported,
                             CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                             dev) != CUDA_SUCCESS || !supported) {
        g_vmm_avail = 0;
        return;
    }

    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = (int)dev;

    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop,
                                      CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        gran == 0) {
        g_vmm_avail = 0;
        return;
    }

    g_vmm_dev   = dev;
    g_vmm_gran  = gran;
    g_vmm_avail = 1;
}

int tuff_vmm_available(void) {
    vmm_probe_once();
    return g_vmm_avail;
}

size_t tuff_vmm_granularity(void) {
    vmm_probe_once();
    return g_vmm_gran;
}

static size_t round_up_gran(size_t bytes, size_t gran) {
    if (bytes == 0) return gran;
    return ((bytes + gran - 1) / gran) * gran;
}

int tuff_vrange_reserve(tuff_vrange_t *r, size_t bytes) {
    if (!r) return -1;
    memset(r, 0, sizeof(*r));
    if (!tuff_vmm_available()) return -1;

    size_t gran = tuff_vmm_granularity();
    size_t res  = round_up_gran(bytes, gran);
    size_t n_g  = res / gran;

    CUdeviceptr base = 0;
    CUresult cr = cuMemAddressReserve(&base, res, gran, 0, 0);
    if (cr != CUDA_SUCCESS || base == 0) {
        return -1;
    }

    CUmemGenericAllocationHandle *h =
        (CUmemGenericAllocationHandle *)calloc(n_g, sizeof(CUmemGenericAllocationHandle));
    if (!h) {
        cuMemAddressFree(base, res);
        return -1;
    }

    r->base         = base;
    r->reserved     = res;
    r->gran         = gran;
    r->h            = h;
    r->mapped_bytes = 0;
    return 0;
}

int tuff_vrange_map_range(tuff_vrange_t *r, size_t off, size_t len) {
    if (!r || !r->base || !r->h || r->gran == 0) return -1;
    if (len == 0) return 0;
    if (off > r->reserved || len > r->reserved - off) return -1;

    size_t gran = r->gran;
    size_t g0   = off / gran;
    size_t g1   = (off + len + gran - 1) / gran;

    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = (int)g_vmm_dev;

    CUmemAccessDesc acc;
    memset(&acc, 0, sizeof(acc));
    acc.location = prop.location;
    acc.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    for (size_t g = g0; g < g1; ++g) {
        if (r->h[g] != 0) continue;

        CUmemGenericAllocationHandle hd = 0;
        if (cuMemCreate(&hd, gran, &prop, 0) != CUDA_SUCCESS) {
            return -1;
        }
        CUdeviceptr va = r->base + (CUdeviceptr)(g * gran);
        if (cuMemMap(va, gran, 0, hd, 0) != CUDA_SUCCESS) {
            cuMemRelease(hd);
            return -1;
        }
        if (cuMemSetAccess(va, gran, &acc, 1) != CUDA_SUCCESS) {
            cuMemUnmap(va, gran);
            cuMemRelease(hd);
            return -1;
        }
        r->h[g] = hd;
        r->mapped_bytes += gran;
    }
    return 0;
}

void tuff_vrange_unmap_range(tuff_vrange_t *r, size_t off, size_t len) {
    if (!r || !r->base || !r->h || r->gran == 0 || len == 0) return;
    if (off >= r->reserved) return;
    if (len > r->reserved - off) len = r->reserved - off;

    size_t gran = r->gran;
    size_t g0   = (off + gran - 1) / gran;
    size_t g1   = (off + len) / gran;
    if (g0 >= g1) return;

    int any = 0;
    for (size_t g = g0; g < g1; ++g) {
        if (r->h[g] != 0) { any = 1; break; }
    }
    if (!any) return;

    (void)cudaDeviceSynchronize();

    for (size_t g = g0; g < g1; ++g) {
        if (r->h[g] == 0) continue;
        CUdeviceptr va = r->base + (CUdeviceptr)(g * gran);
        (void)cuMemUnmap(va, gran);
        (void)cuMemRelease(r->h[g]);
        r->h[g] = 0;
        if (r->mapped_bytes >= gran) r->mapped_bytes -= gran;
        else r->mapped_bytes = 0;
    }
}

void tuff_vrange_free(tuff_vrange_t *r) {
    if (!r) return;
    if (r->base && r->reserved > 0) {
        tuff_vrange_unmap_range(r, 0, r->reserved);
        (void)cuMemAddressFree(r->base, r->reserved);
    }
    free(r->h);
    memset(r, 0, sizeof(*r));
}
