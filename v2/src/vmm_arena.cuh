#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace leanlab {

// Query currently free device VRAM (bytes) via CUDA Driver API (falls back to runtime API).
size_t vmm_query_free_vram();

// Lazy CUDA Driver Virtual Memory Management (VMM) buffer.
// Reserves a contiguous virtual address range once via cuMemAddressReserve,
// then commits/unmaps physical chunks (aligned to max(2 MiB, device alloc granularity))
// on demand with cuMemCreate / cuMemMap / cuMemSetAccess.
class VmmBuffer {
public:
    VmmBuffer() = default;
    ~VmmBuffer();

    VmmBuffer(const VmmBuffer &) = delete;
    VmmBuffer &operator=(const VmmBuffer &) = delete;
    VmmBuffer(VmmBuffer &&other) noexcept;
    VmmBuffer &operator=(VmmBuffer &&other) noexcept;

    // Reserve virtual address space up to `max_bytes` (rounded up to chunk granularity).
    bool reserve(size_t max_bytes);

    // Ensure at least `need_bytes` are physically backed (rounded up to chunk granularity).
    bool ensure_committed(size_t need_bytes);

    // Unmap and release physical chunks strictly beyond `keep_bytes` (rounded up to granularity).
    bool shrink_to(size_t keep_bytes);

    // Unmap and release all physical chunks and free the virtual address reservation.
    void release();

    uint8_t *ptr() const { return reinterpret_cast<uint8_t *>(base_va_); }
    size_t committed_bytes() const { return committed_bytes_; }
    size_t reserved_bytes() const { return reserved_bytes_; }
    size_t granularity() const { return chunk_bytes_; }

private:
    uintptr_t base_va_         = 0; // CUdeviceptr
    size_t    reserved_bytes_  = 0;
    size_t    committed_bytes_ = 0;
    size_t    chunk_bytes_     = 0;
    int       device_          = 0;
    std::vector<uint64_t> handles_; // CUmemGenericAllocationHandle per committed chunk
};

} // namespace leanlab
