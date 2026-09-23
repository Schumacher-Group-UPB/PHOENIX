#pragma once

/**
 * @file dispatcher_cuda.hpp
 * @brief CUDA realization of the backend-neutral Dispatcher.
 *
 * Everything generic — the solverSequence flow, the templated RK step verbs, the
 * halo synchronization, the named-parameter verbs, the reductions and the
 * full-grid <-> subgrid halo transfers — lives on the base class
 * (include/backend/dispatcher.hpp + include/backend/dispatcher_steps.hpp +
 * include/backend/reduce_plan.hpp).
 * What is genuinely CUDA is:
 *   - the CUDA-graph plan primitives (capture / instantiate / launch / destroy),
 *   - the Buffer / FFT / RNG factories.
 */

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
    /**
     * @brief Construct the CUDA dispatcher for one solver.
     * @param solver  the solver whose matrices and parameters the step verbs read.
     */
    explicit DispatcherCUDA( Solver& solver );
    /**
     * @brief Virtual destructor; tears down the CUDA graph plan and device resources.
     */
    ~DispatcherCUDA() override;

    /**
     * @brief Mark the recorded plan stale so the next solverSequence re-records.
     */
    void invalidate() override;

    /**
     * @brief Create a CUDA Buffer: device allocation + on-demand host side, get()/set()
     * per the persistence flags.
     */
    std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) override;

    /**
     * @brief Create the cuFFT backend of the device-FFT abstraction.
     */
    std::unique_ptr<Compute::Device::FFT> getFFT() override;

    /**
     * @brief Create the CUDA autotuner (device block-size limit).
     */
    std::unique_ptr<Autotuner> makeAutotuner() override;

    /**
     * @brief The device's static shared-memory-per-block limit, in bytes.
     *
     * Deliberately `cudaDevAttrMaxSharedMemoryPerBlock`, not the `...Optin`
     * attribute: the fused-RK emitter requests STATIC `groupshared`, which the
     * larger opt-in budget does not cover without a cudaFuncSetAttribute call.
     * Falls back to the conservative 48 KiB when the query fails.
     */
    long long fusedSharedMemoryBudget() const override;

    /**
     * @brief The device's streaming-multiprocessor count (fused occupancy probe).
     */
    int deviceMultiprocessorCount() const override;

    /**
     * @brief Create the CUDA RNG backend of the device-RNG abstraction; engine
     * selection follows system.rng_engine (philox default, curand opt-in).
     */
    std::unique_ptr<Compute::Device::RNG> getRNG() override;

    // The reduction verbs are not overridden here: they are backend-neutral on
    // Dispatcher (source/backend/dispatcher.cpp). CUDA only supplies the Buffer
    // they run on, through getBuffer().

    /**
     * @brief Gather the per-subgrid buffers into one full grid (DSL kernel).
     */
    void haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                         const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;
    /**
     * @brief Scatter a full grid back into the halo-padded subgrids (DSL kernel).
     */
    void fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                          const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;

   protected:
    /**
     * @brief Begin capturing kernel submissions into a CUDA graph.
     */
    void beginPlanRecord() override;
    /**
     * @brief End the capture, instantiate the graph and clear the dirty flag.
     */
    void endPlanRecord() override;
    /**
     * @brief Launch the instantiated graph.
     */
    void replayPlan() override;
    /**
     * @brief Destroy the graph and its executable instance.
     */
    void teardownPlan() override;
    /**
     * @brief The stream the recorded plan is captured on.
     */
    StreamHandle planStream() override {
        return stream_;
    }
    /**
     * @brief Whether a graph has been instantiated and is replayable.
     */
    bool planRecorded() const override {
        return graph_created_;
    }

    /**
     * @brief Block until every submission made so far has completed.
     */
    void synchronizeDevice() override;

    /**
     * @brief CUDA timestamps are supported.
     */
    bool supportsTimestamps() const override {
        return true;
    }
    /**
     * @brief Number of timestamp event slots available.
     */
    unsigned timestampCapacity() const override;
    /**
     * @brief Record timestamp event `index` onto the plan stream.
     */
    void recordTimestamp( unsigned index ) override;
    /**
     * @brief Whether a recording is in progress.
     */
    bool planRecording() const override {
        return plan_recording_;
    }
    /**
     * @brief Read elapsed times for `pair_count` timestamp pairs starting at `first`.
     */
    void resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) override;

   private:
    /**
     * @brief Timing events, grown on demand and reused. Recorded on the PLAN stream so
     * stream capture turns them into event-record nodes: the graph then
     * re-timestamps itself on every replay, which is what lets benchmarking keep
     * the graph instead of bypassing it.
     */
    std::vector<cudaEvent_t> timestamps_;
    bool plan_recording_ = false; ///< true between beginPlanRecord and endPlanRecord
    /**
     * @brief Grow the timestamp event pool to cover slot `index`.
     */
    void ensureTimestamps( unsigned index );

    /**
     * @brief CUDA-graph state.
     */
    bool            graph_created_ = false; ///< whether instance_ is instantiated
    cudaGraph_t     graph_         = nullptr; ///< the captured graph
    cudaGraphExec_t instance_      = nullptr; ///< the instantiated executable graph
    cudaStream_t    stream_        = nullptr; ///< the capture stream

};

} // namespace PHOENIX
