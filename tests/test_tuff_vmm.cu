#include "tuff_vmm.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void vmm_write_kernel(uint32_t *ptr, size_t n, uint32_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ptr[i] = seed ^ (uint32_t)i;
}

__global__ void vmm_verify_kernel(const uint32_t *ptr, size_t n, uint32_t seed, int *errs) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && ptr[i] != (seed ^ (uint32_t)i)) {
        atomicAdd(errs, 1);
    }
}

int main(void) {
    if (!tuff_vmm_available()) {
        fprintf(stderr, "FAIL: tuff_vmm_available() returned 0\n");
        return 1;
    }
    size_t gran = tuff_vmm_granularity();
    printf("VMM supported, granularity=%zu MiB\n", gran >> 20);

    tuff_vrange_t r;
    const size_t res_bytes = 64ULL << 20;
    const size_t map_bytes = 10ULL << 20;
    if (tuff_vrange_reserve(&r, res_bytes) != 0) {
        fprintf(stderr, "FAIL: reserve 64 MiB\n");
        return 1;
    }

    size_t free_before = 0, total = 0;
    cudaMemGetInfo(&free_before, &total);

    if (tuff_vrange_map_range(&r, 0, map_bytes) != 0) {
        fprintf(stderr, "FAIL: map 10 MiB\n");
        tuff_vrange_free(&r);
        return 1;
    }
    size_t free_mapped = 0;
    cudaMemGetInfo(&free_mapped, &total);
    printf("mapped=%zu MiB, free_before=%zu MiB, free_mapped=%zu MiB\n",
           r.mapped_bytes >> 20, free_before >> 20, free_mapped >> 20);

    size_t n_words = map_bytes / sizeof(uint32_t);
    int *d_errs = NULL;
    cudaMalloc(&d_errs, sizeof(int));
    cudaMemset(d_errs, 0, sizeof(int));

    uint32_t *dp = (uint32_t *)tuff_vrange_ptr(&r, 0);
    int blocks = (int)((n_words + 255) / 256);
    vmm_write_kernel<<<blocks, 256>>>(dp, n_words, 0xA55AA55Au);
    vmm_verify_kernel<<<blocks, 256>>>(dp, n_words, 0xA55AA55Au, d_errs);
    cudaDeviceSynchronize();

    int h_errs = -1;
    cudaMemcpy(&h_errs, d_errs, sizeof(int), cudaMemcpyDeviceToHost);
    if (h_errs != 0) {
        fprintf(stderr, "FAIL: first write/verify errs=%d\n", h_errs);
        return 1;
    }

    tuff_vrange_unmap_range(&r, 0, r.reserved);
    size_t free_unmapped = 0;
    cudaMemGetInfo(&free_unmapped, &total);
    printf("after unmap: mapped=%zu MiB, free_unmapped=%zu MiB\n",
           r.mapped_bytes >> 20, free_unmapped >> 20);
    if (free_unmapped <= free_mapped) {
        fprintf(stderr, "FAIL: free VRAM did not increase after unmap (%zu <= %zu)\n",
                free_unmapped, free_mapped);
        return 1;
    }

    if (tuff_vrange_map_range(&r, 0, map_bytes) != 0) {
        fprintf(stderr, "FAIL: remap 10 MiB\n");
        return 1;
    }
    cudaMemset(d_errs, 0, sizeof(int));
    vmm_write_kernel<<<blocks, 256>>>(dp, n_words, 0x12345678u);
    vmm_verify_kernel<<<blocks, 256>>>(dp, n_words, 0x12345678u, d_errs);
    cudaDeviceSynchronize();
    cudaMemcpy(&h_errs, d_errs, sizeof(int), cudaMemcpyDeviceToHost);
    if (h_errs != 0) {
        fprintf(stderr, "FAIL: remap write/verify errs=%d\n", h_errs);
        return 1;
    }

    cudaFree(d_errs);
    tuff_vrange_free(&r);
    printf("PASS: test_tuff_vmm\n");
    return 0;
}
