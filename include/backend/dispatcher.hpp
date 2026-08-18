#pragma once

#include <functional>
#include <memory>
#include <string>

#include "backend/buffer.hpp"
#include "compute/device/fft.hpp"
#include "compute/device/rng.hpp"

namespace PHOENIX {

// Backend abstraction for the execution-plan submission primitive (I-6 / A3).
// The coarse verbs here are plan-level: record once, replay per iteration,
// re-record on invalidation. The per-kernel RK step verbs are templated (the
// Butcher weights are compile-time template arguments) and therefore live on
// the concrete per-backend dispatcher (see backend/cuda/dispatcher_cuda.hpp).
class Dispatcher {
   public:
    // Submits the per-iteration kernel sequence (the RK step content). Executed
    // once per subgrid during recording; on replay the recorded plan runs.
    using SequenceContent = std::function<void()>;

    virtual ~Dispatcher() = default;

    // Record `content` as an execution plan and submit it. Re-records when the
    // plan is invalidated (parameters_are_dirty) or must be bypassed
    // (benchmarking active). O(1) virtual dispatch per iteration; no per-kernel
    // virtual dispatch.
    virtual void solverSequence( bool with_graph, const SequenceContent& content ) = 0;

    // Invalidate the recorded plan; the next solverSequence re-records.
    virtual void invalidate() = 0;

    // Create a backend memory handle (I-5). `flags` follows the H6 protocol
    // (at least one of persistent_host / persistent_device must be set).
    // Matrices (A6) build their per-subgrid allocations on these Buffers.
    virtual std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) = 0;

    // Create a backend device-FFT handle (D-32). The concrete backend owns the
    // plan cache; cuFFT today, VkFFT with the Vulkan backend (subplan 21).
    virtual std::unique_ptr<Compute::Device::FFT> getFFT() = 0;

    // Create a backend device-RNG handle (D-15). The default engine is
    // counter-based Philox (cross-backend reproducible); the concrete backend
    // may additionally expose a native engine (cuRAND) via its own factory.
    virtual std::unique_ptr<Compute::Device::RNG> getRNG() = 0;
};

} // namespace PHOENIX
