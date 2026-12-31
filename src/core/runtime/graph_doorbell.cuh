#pragma once
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <utility>

namespace leanlab {
namespace runtime {

// Owning stream + event bundle extracted from engine.cu. Owns the primary
// compute/copy streams, the router event, and the optional PCIe miss events.
// The CUDA calls and teardown order match the original monolithic engine.
class StreamContext {
public:
    static constexpr int PCIE_SLOTS = 2;

    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t  ev_router = nullptr;
    cudaEvent_t  ev_pcie[PCIE_SLOTS]{};

    StreamContext() = default;
    ~StreamContext() { destroy(); }
    StreamContext(const StreamContext &) = delete;
    StreamContext &operator=(const StreamContext &) = delete;

    bool initialize() {
        if (cudaStreamCreate(&stream) != cudaSuccess) {
            stream = nullptr;
            return false;
        }
        if (cudaStreamCreate(&copy_stream) != cudaSuccess) {
            copy_stream = nullptr;
            destroy();
            return false;
        }
        if (cudaEventCreateWithFlags(&ev_router, cudaEventDisableTiming) != cudaSuccess) {
            ev_router = nullptr;
            destroy();
            return false;
        }
        return true;
    }

    bool initialize_pcie_event(int slot) {
        if (slot < 0 || slot >= PCIE_SLOTS) return false;
        if (cudaEventCreateWithFlags(&ev_pcie[slot], cudaEventDisableTiming) != cudaSuccess) {
            ev_pcie[slot] = nullptr;
            return false;
        }
        return true;
    }

    void destroy_pcie_event(int slot) {
        if (slot < 0 || slot >= PCIE_SLOTS) return;
        if (ev_pcie[slot]) {
            cudaEventDestroy(ev_pcie[slot]);
            ev_pcie[slot] = nullptr;
        }
    }

    void sync() const {
        if (stream) cudaStreamSynchronize(stream);
    }

    void destroy() {
        for (int i = 0; i < PCIE_SLOTS; ++i) destroy_pcie_event(i);
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (copy_stream) {
            cudaStreamSynchronize(copy_stream);
            cudaStreamDestroy(copy_stream);
            copy_stream = nullptr;
        }
        if (ev_router) {
            cudaEventDestroy(ev_router);
            ev_router = nullptr;
        }
    }
};

// Host-side mapped-doorbell spin wait (was the spin_wait lambda in engine.cu).
// Preserves the exact pause/acquire-release/timeout behavior and log line.
struct DoorbellSpin {
    static constexpr double kDefaultTimeoutMs = 5000.0;

    static double now_ms() {
        using clk = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(
            clk::now().time_since_epoch()).count();
    }

    static bool wait(
        volatile int *flag,
        int val,
        volatile int *abort_flag = nullptr,
        double timeout_ms = kDefaultTimeoutMs
    ) {
        const double ts0 = now_ms();
        while (*flag < val) {
            #if defined(__x86_64__)
            asm volatile("pause" ::: "memory");
            #endif
            if ((now_ms() - ts0) > timeout_ms) {
                if (abort_flag) *abort_flag = 1;
                std::atomic_thread_fence(std::memory_order_release);
                std::fprintf(stderr, "[leanlab] Doorbell timeout (want %d got %d)\n",
                             val, static_cast<int>(*flag));
                return false;
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        return true;
    }
};

// Owning CUDA Graph executable wrapper with the exact capture/instantiate/
// launch-or-capture policy used by engine.cu (per-layer graphs + whole-model
// verify + MTP draft). No hidden virtual dispatch or graph mutation.
class GraphHandle {
public:
    GraphHandle() = default;
    ~GraphHandle() { reset(); }
    GraphHandle(const GraphHandle &) = delete;
    GraphHandle &operator=(const GraphHandle &) = delete;
    GraphHandle(GraphHandle &&other) noexcept : exec_(other.exec_) { other.exec_ = nullptr; }
    GraphHandle &operator=(GraphHandle &&other) noexcept {
        if (this != &other) {
            reset();
            exec_ = other.exec_;
            other.exec_ = nullptr;
        }
        return *this;
    }

    explicit operator bool() const { return exec_ != nullptr; }
    bool valid() const { return exec_ != nullptr; }
    cudaGraphExec_t get() const { return exec_; }

    void reset() {
        if (exec_) {
            cudaGraphExecDestroy(exec_);
            exec_ = nullptr;
        }
    }

    bool launch(cudaStream_t stream) const {
        if (!exec_) return false;
        return cudaGraphLaunch(exec_, stream) == cudaSuccess;
    }

    // Instantiate from an already-ended graph. The graph remains owned by the
    // caller (matching engine.cu's capture blocks).
    bool instantiate(cudaGraph_t graph) {
        reset();
        if (!graph || cudaGraphInstantiate(&exec_, graph, 0) != cudaSuccess || !exec_) {
            exec_ = nullptr;
            return false;
        }
        return true;
    }

    template <typename Fn>
    bool capture(cudaStream_t stream, Fn &&fn) {
        reset();
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess ||
            cap_st != cudaStreamCaptureStatusNone) {
            (void)cudaGetLastError();
            return false;
        }
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        fn();
        cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
        if (end_err != cudaSuccess || !graph) {
            if (graph) cudaGraphDestroy(graph);
            (void)cudaGetLastError();
            return false;
        }
        const bool ok = instantiate(graph);
        cudaGraphDestroy(graph);
        return ok;
    }

    template <typename Fn>
    bool capture_and_launch(cudaStream_t stream, Fn &&fn) {
        return capture(stream, std::forward<Fn>(fn)) && launch(stream);
    }

    // Exact launch-or-capture policy from engine.cu::Impl::launch_or_capture:
    // disabled/failed => eager fn(); existing graph => replay; first warm call
    // => eager fn(); second call => capture once, instantiate, then launch.
    template <typename Fn>
    static void launch_or_capture(
        GraphHandle &handle,
        bool &warm,
        bool &fail,
        cudaStream_t stream,
        bool enabled,
        Fn &&fn
    ) {
        if (!enabled || fail) {
            fn();
            return;
        }
        if (handle.valid()) {
            (void)handle.launch(stream);
            return;
        }
        if (!warm) {
            warm = true;
            fn();
            return;
        }
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess ||
            cap_st != cudaStreamCaptureStatusNone) {
            fn();
            return;
        }
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void)cudaGetLastError();
            fail = true;
            fn();
            return;
        }
        fn();
        cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
        if (end_err != cudaSuccess || !graph) {
            if (graph) cudaGraphDestroy(graph);
            (void)cudaGetLastError();
            fail = true;
            fn();
            return;
        }
        cudaError_t inst_err = cudaGraphInstantiate(&handle.exec_, graph, 0);
        cudaGraphDestroy(graph);
        if (inst_err != cudaSuccess || !handle.exec_) {
            handle.exec_ = nullptr;
            (void)cudaGetLastError();
            fail = true;
            fn();
            return;
        }
        (void)cudaGraphLaunch(handle.exec_, stream);
    }

private:
    cudaGraphExec_t exec_ = nullptr;
};

} // namespace runtime

using runtime::DoorbellSpin;
using runtime::GraphHandle;
using runtime::StreamContext;

} // namespace leanlab
