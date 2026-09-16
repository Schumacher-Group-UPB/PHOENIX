#pragma once

// CUDA realization of the backend-neutral Dispatcher.
//
// Everything generic — the solverSequence flow, the templated RK step verbs, the
// halo synchronization, the named-parameter verbs, the reductions and the
// full-grid <-> subgrid halo transfers — lives on the base class
// (include/backend/dispatcher.hpp + include/backend/dispatcher_steps.hpp +
// include/backend/reduce_plan.hpp).
// What is genuinely CUDA is:
//   - the CUDA-graph plan primitives (capture / instantiate / launch / destroy),
//   - the Buffer / FFT / RNG factories.

#include <vector>
#include "backend/dispatcher.hpp"
#include "backend/dispatcher_steps.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/cuda/launch_shape_cuda.hpp"
#include "core/types.hpp"
#include <cuda_runtime.h>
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

    // NOTE: the reduction verbs are NOT overridden here any more — they are
    // backend-neutral on Dispatcher (source/backend/dispatcher.cpp). CUDA only
    // supplies the Buffer they run on, through getBuffer().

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
    bool            graph_created_ = false;
    cudaGraph_t     graph_         = nullptr;
    cudaGraphExec_t instance_      = nullptr;
    cudaStream_t    stream_        = nullptr;

};

} // namespace PHOENIX
