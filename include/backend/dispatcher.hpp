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

// Backend abstraction for the execution-plan submission primitive.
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

    // Create a backend memory handle. `flags` follows the persistence protocol
    // (at least one of persistent_host / persistent_device must be set).
    // Matrices build their per-subgrid allocations on these Buffers.
    virtual std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) = 0;

    // Create a backend device-FFT handle. The concrete backend owns the plan
    // cache; cuFFT today, VkFFT with the Vulkan backend.
    virtual std::unique_ptr<Compute::Device::FFT> getFFT() = 0;

    // Create a backend device-RNG handle. The default engine is counter-based
    // Philox (cross-backend reproducible); the concrete backend may additionally
    // expose a native engine (cuRAND) via its own factory.
    virtual std::unique_ptr<Compute::Device::RNG> getRNG() = 0;

    // Named-parameter model: per-type device vectors + name map
    // (DeviceArguments), backend-neutral. Params are read by kernels as vector
    // loads (`arguments.<type>[index]`); value updates go host -> device via
    // setParameter + parameters().syncToDevice() — pointer indirection, so no
    // plan re-record is required. The param Buffers come from getBuffer
    // (PersistentDevice). Implemented non-virtual on the base (DeviceArguments
    // is backend-neutral).
    DeviceArguments& parameters();
    DeviceArguments::Index createParameter( const std::string& name, DSL::VectorType type, double value = 0.0 );
    void setParameter( const std::string& name, double value );
    double getParameter( const std::string& name ) const;

    // Reduction verbs. Reduce `count` elements of the given device element type
    // `elem`, starting `offset` elements into the buffer's device side. The type
    // is authoritative (the size and complex/real family are derived from it via
    // DSL::vectorTypeSize / vectorRank) — a bare byte size would be ambiguous
    // (8 bytes is both Complex32 and Float64). Runs on the backend's default
    // stream; deterministic (two-pass block reduction).
    // Semantics: norm = sum of |element|^2 (real), extrema = min/max of
    // |element|^2 (real pair), sum = plain element sum (complex).
    virtual Type::real reduceNorm( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) = 0;
    virtual std::pair<Type::real, Type::real> reduceExtrema( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) = 0;
    virtual Type::complex reduceSum( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) = 0;

    // Full-grid <-> subgrid halo gather/scatter. `full_grid` is the whole-grid
    // buffer, `subgrid_ptrs` the device array of per-subgrid base pointers
    // (void**); the element type `elem` selects the kernel and element size.
    // The geometry is the MATRIX's own layout (HaloTransferGeometry) — it may
    // differ from the solver's (e.g. the 1x1 / halo-0 fft display matrices) —
    // and must match the retired AOT kernels' per-matrix behavior exactly.
    // `stream` may be the default (0) or the recorded-plan stream.
    virtual void haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                 const HaloTransferGeometry& geometry, Type::stream_t stream = 0 ) = 0;
    virtual void fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                  const HaloTransferGeometry& geometry, Type::stream_t stream = 0 ) = 0;

   protected:
    // Lazily created by parameters(); Buffers via getBuffer. Subclasses never
    // touch it directly.
    std::unique_ptr<DeviceArguments> params_;
};

} // namespace PHOENIX
