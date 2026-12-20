#include "vmm_arena.cuh"
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <utility>

namespace leanlab {

static constexpr size_t kMinChunkBytes = 2ULL * 1024ULL * 1024ULL; // 2 MiB

static inline size_t vmm_align_up(size_t x, size_t a) {
    return (x + (a - 1)) & ~(a - 1);
}

static inline size_t vmm_lcm(size_t a, size_t b) {
    size_t x = a, y = b;
    while (y != 0) {
        size_t t = x % y;
        x = y;
        y = t;
    }
    return (a / x) * b;
}

static bool vmm_ensure_ctx(int *out_dev) {
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
        // Initialize runtime primary context if not yet active.
        cudaError_t rerr = cudaFree(nullptr);
        if (rerr != cudaSuccess) {
            std::fprintf(stderr, "[vmm_arena] cudaFree(0) failed: %s\n", cudaGetErrorString(rerr));
            return false;
        }
    }
    int dev = 0;
    cudaError_t derr = cudaGetDevice(&dev);
    if (derr != cudaSuccess) {
        std::fprintf(stderr, "[vmm_arena] cudaGetDevice failed: %s\n", cudaGetErrorString(derr));
        return false;
    }
    if (out_dev) *out_dev = dev;
    return true;
}

size_t vmm_query_free_vram() {
    size_t free_b = 0, total_b = 0;
    if (vmm_ensure_ctx(nullptr) && cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS) {
        return free_b;
    }
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        return free_b;
    }
    return 0;
}

VmmBuffer::~VmmBuffer() {
    release();
}

VmmBuffer::VmmBuffer(VmmBuffer &&other) noexcept
    : base_va_(other.base_va_),
      reserved_bytes_(other.reserved_bytes_),
      committed_bytes_(other.committed_bytes_),
      chunk_bytes_(other.chunk_bytes_),
      device_(other.device_),
      handles_(std::move(other.handles_)) {
    other.base_va_ = 0;
    other.reserved_bytes_ = 0;
    other.committed_bytes_ = 0;
    other.chunk_bytes_ = 0;
    other.device_ = 0;
}

VmmBuffer &VmmBuffer::operator=(VmmBuffer &&other) noexcept {
    if (this != &other) {
        release();
        base_va_ = other.base_va_;
        reserved_bytes_ = other.reserved_bytes_;
        committed_bytes_ = other.committed_bytes_;
        chunk_bytes_ = other.chunk_bytes_;
        device_ = other.device_;
        handles_ = std::move(other.handles_);
        other.base_va_ = 0;
        other.reserved_bytes_ = 0;
        other.committed_bytes_ = 0;
        other.chunk_bytes_ = 0;
        other.device_ = 0;
    }
    return *this;
}

bool VmmBuffer::reserve(size_t max_bytes) {
    release();
    if (max_bytes == 0) return true;

    int dev = 0;
    if (!vmm_ensure_ctx(&dev)) return false;

    int vmm_supported = 0;
    CUresult r = cuDeviceGetAttribute(
        &vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev);
    if (r != CUDA_SUCCESS || !vmm_supported) {
        std::fprintf(stderr, "[vmm_arena] device %d does not support CUDA VMM\n", dev);
        return false;
    }

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;

    size_t gran = 0;
    r = cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (r != CUDA_SUCCESS || gran == 0) {
        const char *msg = nullptr;
        cuGetErrorString(r, &msg);
        std::fprintf(stderr, "[vmm_arena] cuMemGetAllocationGranularity failed: %s\n",
                     msg ? msg : "unknown");
        return false;
    }

    const size_t chunk = std::max(kMinChunkBytes, vmm_lcm(kMinChunkBytes, gran));
    const size_t reserve_sz = vmm_align_up(max_bytes, chunk);

    CUdeviceptr va = 0;
    r = cuMemAddressReserve(&va, reserve_sz, chunk, 0, 0);
    if (r != CUDA_SUCCESS) {
        const char *msg = nullptr;
        cuGetErrorString(r, &msg);
        std::fprintf(stderr, "[vmm_arena] cuMemAddressReserve(%zu) failed: %s\n",
                     reserve_sz, msg ? msg : "unknown");
        return false;
    }

    base_va_ = static_cast<uintptr_t>(va);
    reserved_bytes_ = reserve_sz;
    committed_bytes_ = 0;
    chunk_bytes_ = chunk;
    device_ = dev;
    return true;
}

bool VmmBuffer::ensure_committed(size_t need_bytes) {
    if (need_bytes <= committed_bytes_) return true;
    if (base_va_ == 0 || chunk_bytes_ == 0) return false;

    const size_t target = vmm_align_up(need_bytes, chunk_bytes_);
    if (target > reserved_bytes_) {
        std::fprintf(stderr, "[vmm_arena] ensure_committed(%zu -> %zu) exceeds reserved %zu\n",
                     need_bytes, target, reserved_bytes_);
        return false;
    }

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;

    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device_;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    while (committed_bytes_ < target) {
        CUmemGenericAllocationHandle handle = 0;
        CUresult r = cuMemCreate(&handle, chunk_bytes_, &prop, 0);
        if (r != CUDA_SUCCESS) {
            const char *msg = nullptr;
            cuGetErrorString(r, &msg);
            std::fprintf(stderr, "[vmm_arena] cuMemCreate(%zu) failed at offset %zu: %s\n",
                         chunk_bytes_, committed_bytes_, msg ? msg : "unknown");
            return false;
        }

        const CUdeviceptr map_va = static_cast<CUdeviceptr>(base_va_ + committed_bytes_);
        r = cuMemMap(map_va, chunk_bytes_, 0, handle, 0);
        if (r != CUDA_SUCCESS) {
            const char *msg = nullptr;
            cuGetErrorString(r, &msg);
            std::fprintf(stderr, "[vmm_arena] cuMemMap failed at offset %zu: %s\n",
                         committed_bytes_, msg ? msg : "unknown");
            cuMemRelease(handle);
            return false;
        }

        r = cuMemSetAccess(map_va, chunk_bytes_, &access, 1);
        if (r != CUDA_SUCCESS) {
            const char *msg = nullptr;
            cuGetErrorString(r, &msg);
            std::fprintf(stderr, "[vmm_arena] cuMemSetAccess failed at offset %zu: %s\n",
                         committed_bytes_, msg ? msg : "unknown");
            cuMemUnmap(map_va, chunk_bytes_);
            cuMemRelease(handle);
            return false;
        }

        handles_.push_back(static_cast<uint64_t>(handle));
        committed_bytes_ += chunk_bytes_;
    }

    return true;
}

bool VmmBuffer::shrink_to(size_t keep_bytes) {
    if (base_va_ == 0 || chunk_bytes_ == 0) return (keep_bytes == 0);
    const size_t target = vmm_align_up(keep_bytes, chunk_bytes_);
    if (target >= committed_bytes_) return true;

    bool ok = true;
    while (committed_bytes_ > target && !handles_.empty()) {
        const size_t new_committed = committed_bytes_ - chunk_bytes_;
        const CUdeviceptr unmap_va = static_cast<CUdeviceptr>(base_va_ + new_committed);
        const CUmemGenericAllocationHandle handle =
            static_cast<CUmemGenericAllocationHandle>(handles_.back());
        handles_.pop_back();

        CUresult r1 = cuMemUnmap(unmap_va, chunk_bytes_);
        CUresult r2 = cuMemRelease(handle);
        if (r1 != CUDA_SUCCESS || r2 != CUDA_SUCCESS) {
            ok = false;
        }
        committed_bytes_ = new_committed;
    }
    return ok;
}

void VmmBuffer::release() {
    if (base_va_ != 0) {
        (void)shrink_to(0);
        if (reserved_bytes_ > 0) {
            (void)cuMemAddressFree(static_cast<CUdeviceptr>(base_va_), reserved_bytes_);
        }
    }
    handles_.clear();
    base_va_ = 0;
    reserved_bytes_ = 0;
    committed_bytes_ = 0;
    chunk_bytes_ = 0;
    device_ = 0;
}

} // namespace leanlab
