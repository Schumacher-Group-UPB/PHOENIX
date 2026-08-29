#pragma once

// CUDA realization of the backend-neutral Dispatcher.
//
// Everything generic — the solverSequence flow, the templated RK step verbs, the
// halo synchronization, the named-parameter verbs and the reduction planning —
// lives on the base class (include/backend/dispatcher.hpp +
// include/backend/dispatcher_steps.hpp + include/backend/reduce_plan.hpp).
// What is genuinely CUDA is:
//   - the CUDA-graph plan primitives (capture / instantiate / launch / destroy),
//   - the Buffer / FFT / RNG factories,
//   - the typed device -> host readback tail of the reductions,
//   - the full-grid <-> subgrid halo transfer launches.

#include <vector>
#include "backend/dispatcher.hpp"
#include "backend/dispatcher_steps.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/cuda/launch_shape_cuda.hpp"
#include "backend/reduce_plan.hpp"
#include "backend/reduce_types.hpp"
#include "core/types.hpp"
#include "backend/cuda/cuda_macro.cuh"
#include "solver/solver.hpp"

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace PHOENIX {

class DispatcherCUDA final : public Dispatcher {
   public:
    explicit DispatcherCUDA( Solver& solver );
    ~DispatcherCUDA() override;

    // Dispatcher plan verbs.
    void invalidate() override;

    // Create a CUDA Buffer: device allocation + on-demand host side, get()/set()
    // per the persistence flags.
    std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) override;

    // Create the cuFFT backend of the device-FFT abstraction.
    std::unique_ptr<Compute::Device::FFT> getFFT() override;

    // Create the CUDA autotuner (CUDA-event timing, device block-size limit).
    std::unique_ptr<Autotuner> makeAutotuner() override;

    // Create the CUDA RNG backend of the device-RNG abstraction; engine
    // selection follows system.rng_engine (philox default, curand opt-in).
    std::unique_ptr<Compute::Device::RNG> getRNG() override;

    // Reduction verbs: two-pass block reduction over the buffer's device side
    // (DSL kernels). Element type selected by `elem` (the authoritative device
    // VectorType). Kernel/geometry selection comes from Reduce::makePlan;
    // implemented in dispatcher_cuda.cu.
    Type::real reduceNorm( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) override;
    std::pair<Type::real, Type::real> reduceExtrema( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) override;
    Type::complex reduceSum( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) override;

    // Full-grid <-> subgrid halo gather/scatter (DSL kernels).
    void haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                         const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;
    void fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                          const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;

   protected:
    // ---- Plan primitives (CUDA graphs) ----------------------------------- //
    void beginPlanRecord() override;
    void endPlanRecord() override;
    void replayPlan() override;
    void teardownPlan() override;
    StreamHandle planStream() override {
        return stream_;
    }
    bool planRecorded() const override {
        return graph_created_;
    }

    void synchronizeDevice() override;

    bool supportsTimestamps() const override {
        return true;
    }
    unsigned timestampCapacity() const override;
    void recordTimestamp( unsigned index ) override;
    bool planRecording() const override {
        return plan_recording_;
    }
    void resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) override;

   private:
    // Timing events, grown on demand and reused. Recorded on the PLAN stream so
    // stream capture turns them into event-record nodes: the graph then
    // re-timestamps itself on every replay, which is what lets benchmarking keep
    // the graph instead of bypassing it.
    std::vector<cudaEvent_t> timestamps_;
    bool plan_recording_ = false;
    void ensureTimestamps( unsigned index );

    // CUDA-graph state (moved from Solver).
    bool             graph_created_ = false;
    cudaGraph_t      graph_         = nullptr;
    cudaGraphExec_t  instance_      = nullptr;
    cudaStream_t     stream_        = nullptr;
    cudaGraphNode_t* nodes_         = nullptr;
    size_t           num_nodes_     = 0;

    // Reusable device scratch for reduction partials (one Dispatcher per solver
    // thread; reductions are host-serialized). Grown on demand, freed in
    // teardownPlan(). Sizing uses the widest partial type (MinMax == 2 reals).
    void*  reduce_scratch_       = nullptr;
    size_t reduce_scratch_bytes_ = 0;
    void   ensureReduceScratch( size_t bytes );

    // Two-kernel reduction plumbing shared by the reduction verbs. The plan
    // (families, launch shapes, partial counts) is built backend-neutrally by
    // Reduce::makePlan; only the typed readback below is CUDA. The accumulator
    // type Acc is the pass-2 element type (real for abs2, the element type
    // otherwise).
    template <typename T, typename Acc>
    Acc runReduceSum( const Reduce::Plan& plan, const void* base, Type::uint32 count );
    template <typename T>
    std::pair<Type::real, Type::real> runReduceExtrema( const Reduce::Plan& plan, const void* base, Type::uint32 count );

};

} // namespace PHOENIX
