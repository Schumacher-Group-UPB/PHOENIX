#pragma once

/**
 * @file dispatcher_cuda.hpp
 * @brief CUDA realisation of the backend-neutral Dispatcher.
 *
 * Only the CUDA-graph plan primitives and the Buffer / FFT / RNG factories are CUDA-specific; the
 * step verbs, halo exchange and reductions stay backend-neutral on the base class.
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

/**
 * @brief CUDA Dispatcher: records the execution plan as a CUDA graph.
 */
class DispatcherCUDA final : public Dispatcher {
   public:
    /**
     * @brief Creates the CUDA kernel runtime around @p solver and this dispatcher.
     * @param[in,out] solver [Solver&] Solver the dispatcher serves; must outlive it.
     */
    explicit DispatcherCUDA( Solver& solver );
    /**
     * @brief Tears down the graph plan and device resources.
     * @note The events outlive individual plans, since a re-record reuses them, so they are released
     * here rather than in teardownPlan.
     */
    ~DispatcherCUDA() override;

    /**
     * @brief Marks the recorded plan stale so the next solverSequence re-records.
     */
    void invalidate() override;

    /**
     * @brief Creates a CUDA buffer: device allocation plus an on-demand host side.
     * @param[in] bytes [size_t] Size of the allocation in bytes.
     * @param[in] flags [BufferPersistence] Which sides (host, device) keep their contents across syncs.
     * @param[in] name [const std::string&] Label used in diagnostics.
     * @return [std::unique_ptr<Buffer>] A BufferCUDA owned by the caller.
     */
    std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) override;

    /**
     * @brief Creates the cuFFT backend for the run's precision ceiling.
     * @return [std::unique_ptr<Compute::Device::FFT>] An FFTCUDA owned by the caller.
     */
    std::unique_ptr<Compute::Device::FFT> getFFT() override;

    /**
     * @brief Creates the CUDA autotuner, capped by the device's block-size limit.
     * @return [std::unique_ptr<Autotuner>] An AutotunerCUDA owned by the caller.
     */
    std::unique_ptr<Autotuner> makeAutotuner() override;

    /**
     * @brief The device's static shared-memory-per-block limit, falling back to 48 KiB.
     * Queries cudaDevAttrMaxSharedMemoryPerBlock, not the larger opt-in attribute: the fused-RK
     * emitter requests static groupshared, which the opt-in budget does not cover without
     * cudaFuncSetAttribute. Falls back to the conservative 48 KiB when the query fails.
     * @return [long long] Budget in bytes.
     */
    long long fusedSharedMemoryBudget() const override;

    /**
     * @brief The device's streaming-multiprocessor count, or 0 when the query fails.
     * @return [int] Multiprocessor count, or 0 on failure.
     */
    int deviceMultiprocessorCount() const override;

    /**
     * @brief Creates the CUDA RNG backend; the engine follows system.rng_engine.
     * @return [std::unique_ptr<Compute::Device::RNG>] An RngCUDA owned by the caller.
     */
    std::unique_ptr<Compute::Device::RNG> getRNG() override;

    /**
     * @brief Gathers the per-subgrid buffers into one full grid.
     * @param[in,out] full_grid [void*] Device address of the full-grid destination.
     * @param[in] subgrid_ptrs [void*] Device array of per-subgrid base pointers; only read.
     * @param[in] elem [DSL::VectorType] Element type of the matrix.
     * @param[in] geometry [const HaloTransferGeometry&] The matrix's own layout, which may differ from the solver's.
     * @param[in] stream [StreamHandle] Stream the transfer is enqueued on, or none for an eager transfer.
     */
    void haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                         const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;
    /**
     * @brief Scatters a full grid back into the halo-padded subgrids.
     * @param[in,out] full_grid [void*] Device address of the full-grid source.
     * @param[in,out] subgrid_ptrs [void*] Device array of per-subgrid base pointers that receive the data.
     * @param[in] elem [DSL::VectorType] Element type of the matrix.
     * @param[in] geometry [const HaloTransferGeometry&] The matrix's own layout, which may differ from the solver's.
     * @param[in] stream [StreamHandle] Stream the transfer is enqueued on, or none for an eager transfer.
     */
    void fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                          const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;

   protected:
    /**
     * @brief Creates the capture stream and starts recording into a graph.
     */
    void beginPlanRecord() override;
    /**
     * @brief Ends the capture, instantiates the graph and clears the dirty flag.
     * @note The node count is read into a local vector purely for the note; nothing else needs the nodes.
     */
    void endPlanRecord() override;
    /**
     * @brief Launches the instantiated graph onto the plan stream.
     */
    void replayPlan() override;
    /**
     * @brief Destroys the graph, its instance and the capture stream.
     * @note The cached argument lists reference the old subgrid pointer layouts, so they are dropped for
     * the next record. The reduction scratch is a persistent Buffer and is not freed here.
     */
    void teardownPlan() override;
    /**
     * @brief The stream the recorded plan is captured on.
     * @return [StreamHandle] Capture stream of the plan.
     */
    StreamHandle planStream() override {
        return stream_;
    }
    /**
     * @brief Whether a graph has been instantiated and is replayable.
     * @return [bool] true when the instantiated graph exists.
     */
    bool planRecorded() const override {
        return graph_created_;
    }

    /**
     * @brief Blocks until every submission made so far has completed.
     */
    void synchronizeDevice() override;

    /**
     * @brief CUDA timestamps are supported.
     * @return [bool] Always true.
     */
    bool supportsTimestamps() const override {
        return true;
    }
    /**
     * @brief Number of timestamp event slots available.
     * @return [unsigned] Slot count currently allocated in the event pool.
     */
    unsigned timestampCapacity() const override;
    /**
     * @brief Records timestamp event @p index onto the plan stream.
     * The event goes on the plan stream, never the default one, because recording on stream 0 while
     * another stream is capturing makes the plan uncapturable. cudaEventRecordExternal is required
     * during capture: without it the event becomes internal to the graph, usable only as a dependency
     * between nodes, and an outside cudaEventElapsedTime reports 0.
     * @param[in] index [unsigned] Timestamp slot to record; grows the event pool on demand.
     */
    void recordTimestamp( unsigned index ) override;
    /**
     * @brief Whether a recording is in progress.
     * @return [bool] true between plan begin and end.
     */
    bool planRecording() const override {
        return plan_recording_;
    }
    /**
     * @brief Reads elapsed times for @p pair_count timestamp pairs starting at @p first.
     * @param[in] first [unsigned] First timestamp slot of the first pair.
     * @param[in] pair_count [unsigned] Number of consecutive (start, stop) pairs to read.
     * @param[in,out] out_us [std::vector<double>&] Receives one elapsed time in microseconds per pair; unrecorded pairs stay 0.
     * @note A pair that was never recorded makes cudaEventElapsedTime fail rather than return a time;
     * leaving that slot at zero is correct, since the pair simply did not run this step.
     */
    void resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) override;

   private:
    std::vector<cudaEvent_t> timestamps_; ///< Timing event pool, grown on demand. Recorded on the plan stream so capture turns them into event-record nodes: the graph then re-timestamps itself on every replay, which lets benchmarking keep the graph.
    bool plan_recording_ = false; ///< true between beginPlanRecord and endPlanRecord
    /**
     * @brief Grows the timestamp event pool to cover slot @p index.
     * @param[in] index [unsigned] Highest slot index the pool must cover.
     * @note The events are created timing-enabled, which is the default: cudaEventDisableTiming would
     * make them usable as dependencies only.
     */
    void ensureTimestamps( unsigned index );

    bool            graph_created_ = false; ///< whether instance_ is instantiated
    cudaGraph_t     graph_         = nullptr; ///< the captured graph
    cudaGraphExec_t instance_      = nullptr; ///< the instantiated executable graph
    cudaStream_t    stream_        = nullptr; ///< the capture stream

};

}
