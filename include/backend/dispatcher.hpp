#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "backend/buffer.hpp"
#include "backend/device_arguments.hpp"
#include "backend/halo_types.hpp"
#include "cuda/typedef.cuh"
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

    // Named-parameter model (D-28/H3, subplan 14): per-type device vectors +
    // name map (DeviceArguments), backend-neutral. Params are read by kernels
    // as vector loads (`arguments.<type>[index]`); value updates go host ->
    // device via setParameter + parameters().syncToDevice() — pointer
    // indirection, so no plan re-record is required (interface_spec section 3).
    // The param Buffers come from getBuffer (PersistentDevice). Implemented
    // non-virtual on the base (DeviceArguments is backend-neutral).
    DeviceArguments& parameters();
    DeviceArguments::Index createParameter( const std::string& name, DSL::VectorType type, double value = 0.0 );
    void setParameter( const std::string& name, double value );
    double getParameter( const std::string& name ) const;

    // Reduction verbs (I-5 / D-33). Reduce `count` elements of `element_size`
    // bytes, starting `offset` elements into the buffer's device side. Runs on
    // the backend's default stream; deterministic (two-pass block reduction).
    // Semantics: norm = sum of |element|^2 (real), extrema = min/max of
    // |element|^2 (real pair), sum = plain element sum (complex).
    virtual Type::real reduceNorm( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset = 0 ) = 0;
    virtual std::pair<Type::real, Type::real> reduceExtrema( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset = 0 ) = 0;
    virtual Type::complex reduceSum( Buffer& buffer, Type::uint32 count, size_t element_size, Type::uint32 offset = 0 ) = 0;

    // Full-grid <-> subgrid halo gather/scatter (I-6, subplan 16). `full_grid`
    // is the whole-grid buffer, `subgrid_ptrs` the device array of per-subgrid
    // base pointers (T**); the element type is selected by `element_size`. The
    // geometry is the MATRIX's own layout (HaloTransferGeometry) — it may
    // differ from the solver's (e.g. the 1x1 / halo-0 fft display matrices) —
    // and must match the retired AOT kernels' per-matrix behavior exactly.
    // `stream` may be the default (0) or the recorded-plan stream.
    virtual void haloToFullGrid( void* full_grid, void* subgrid_ptrs, size_t element_size,
                                 const HaloTransferGeometry& geometry, Type::stream_t stream = 0 ) = 0;
    virtual void fullGridToHalos( void* full_grid, void* subgrid_ptrs, size_t element_size,
                                  const HaloTransferGeometry& geometry, Type::stream_t stream = 0 ) = 0;

   protected:
    // Lazily created by parameters(); Buffers via getBuffer. Subclasses never
    // touch it directly.
    std::unique_ptr<DeviceArguments> params_;
};

} // namespace PHOENIX
