#pragma once

/**
 * @file dispatcher_vulkan.hpp
 * @brief Vulkan realisation of the backend-neutral Dispatcher.
 *
 * Host-compiler safe and Vulkan-header free: the context, plan command buffer and kernel runtime
 * live behind a pimpl. The plan is a single reusable command buffer, the counterpart of the CUDA
 * graph; reductions and halo transfers are inherited.
 */

#include <memory>
#include <string>
#include <utility>

#include "backend/dispatcher.hpp"

namespace PHOENIX {

/**
 * @brief Vulkan Dispatcher: records the execution plan into one command buffer.
 */
class DispatcherVulkan final : public Dispatcher {
   public:
    /**
     * @brief Constructs the dispatcher for @p solver, which must outlive it.
     * `--gpu N` selects the Vulkan device too, not only the CUDA one; otherwise the picker
     * and the capability report would name a device the run then ignores.
     * @param[in,out] solver [Solver&] Solver the dispatcher serves; must outlive it.
     */
    explicit DispatcherVulkan( Solver& solver );
    /**
     * @brief Tears down the plan and Vulkan device resources.
     * The default order would be wrong: `impl_`, which owns the context and the VMA
     * allocator, is destroyed before the base class's `kernels_`, leaving the kernel runtime
     * to free pipelines, descriptor pools and scalar buffers against a device that no longer
     * exists. Everything that allocates from the context is therefore released first, in
     * reverse dependency order, and `params_` / `reduce_scratch_` / `error_scratch_` / `gather_staging_` are
     * Buffers living on the base class, so they are reset here as well.
     */
    ~DispatcherVulkan() override;

    /**
     * @brief Marks the recorded plan stale so the next solverSequence re-records it.
     */
    void invalidate() override;

    /**
     * @brief Creates a buffer bound to this dispatcher's context.
     * @param[in] bytes [size_t] Size of the allocation in bytes.
     * @param[in] flags [BufferPersistence] Which sides (host, device) keep their contents across syncs.
     * @param[in] name [const std::string&] Label used in diagnostics.
     * @return [std::unique_ptr<Buffer>] A BufferVulkan owned by the caller.
     */
    std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) override;
    /**
     * @brief Creates the VkFFT backend at the run's device-precision ceiling.
     * @return [std::unique_ptr<Compute::Device::FFT>] A VkFFT-backed FFT owned by the caller.
     */
    std::unique_ptr<Compute::Device::FFT> getFFT() override;
    /**
     * @brief Creates the Vulkan autotuner, capped by the device's workgroup limit.
     * It needs the context because the block-size limit comes from the probed capabilities
     * and its timing has to submit on this queue.
     * @return [std::unique_ptr<Autotuner>] An AutotunerVulkan owned by the caller.
     */
    std::unique_ptr<Autotuner> makeAutotuner() override;

    /**
     * @brief The device's `maxComputeSharedMemorySize`; 48 KiB when the probe returned 0.
     * @return [long long] The fused-RK tile fit budget, or the conservative 48 KiB when the probe returned 0.
     */
    long long fusedSharedMemoryBudget() const override;

    /**
     * @brief Vulkan exposes no streaming-multiprocessor count.
     * @return [int] Always 0, which the fused tile probe reads as "no occupancy constraint".
     */
    int deviceMultiprocessorCount() const override {
        return 0;
    }
    /**
     * @brief Creates the Vulkan RNG backend of the device-RNG abstraction.
     * Philox is counter-based and expressed entirely in DSL kernels, so a given seed
     * produces the same stream as CUDA; cuRAND is CUDA native and has no counterpart here.
     * @return [std::unique_ptr<Compute::Device::RNG>] A Philox RNG owned by the caller.
     */
    std::unique_ptr<Compute::Device::RNG> getRNG() override;

    /**
     * @brief Gathers the per-subgrid buffers into one full grid.
     * @param[in,out] full_grid [void*] Device address of the full-grid destination.
     * @param[in,out] subgrid_ptrs [void*] Device array of per-subgrid base pointers.
     * @param[in] elem [DSL::VectorType] Element type of the matrix.
     * @param[in] geometry [const HaloTransferGeometry&] The matrix's own layout, which may differ from the solver's.
     * @param[in] stream [StreamHandle] Command buffer the transfer is recorded into, or none for an eager transfer.
     */
    void haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem, const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;
    /**
     * @brief Scatters a full grid back into the halo-padded subgrids.
     * @param[in,out] full_grid [void*] Device address of the full-grid source.
     * @param[in,out] subgrid_ptrs [void*] Device array of per-subgrid base pointers that receive the data.
     * @param[in] elem [DSL::VectorType] Element type of the matrix.
     * @param[in] geometry [const HaloTransferGeometry&] The matrix's own layout, which may differ from the solver's.
     * @param[in] stream [StreamHandle] Command buffer the transfer is recorded into, or none for an eager transfer.
     */
    void fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem, const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;

   protected:
    /**
     * @brief Begins recording the plan's command buffer.
     * @note The previous recording may still be executing; resetting it under the GPU is
     *       undefined behaviour, so this waits on the plan fence first.
     */
    void beginPlanRecord() override;
    /**
     * @brief Ends the recording and marks the plan current for the current parameters.
     */
    void endPlanRecord() override;
    /**
     * @brief Submits the recorded command buffer and blocks on its fence.
     * The blocking submit is deliberate: the solver re-uploads per-step parameters through
     * single-buffered mapped copies immediately after this, so the plan must have finished
     * reading them before the next step overwrites them. The fence is already signalled
     * because the previous replay ended on waitForPlan() and submitPlan() resets and
     * re-signals it together, so it is never left reset-and-unsubmitted.
     */
    void replayPlan() override;
    /**
     * @brief Waits out any in-flight submission and clears the recording state.
     */
    void teardownPlan() override;
    /**
     * @brief The plan's command buffer while a recording is in progress, else null.
     * @return [StreamHandle] Plan command buffer, or null outside a recording.
     * @note Outside a recording the kernel runtime must fall back to its own immediate
     *       submission; a stale command buffer handle would silently break that path.
     */
    StreamHandle planStream() override;
    /**
     * @brief True when a plan has been recorded and is replayable.
     * @return [bool] true when a recorded plan exists.
     */
    bool planRecorded() const override;
    /**
     * @brief Blocks until everything submitted on the compute queue has completed.
     * @note Waiting on the queue covers both the fenced plan replay and the immediate
     *       launch path without tracking which one is outstanding.
     */
    void synchronizeDevice() override;

    /**
     * @brief True when the compute queue can write timestamps.
     * @return [bool] true when the queue supports timestamps.
     */
    bool supportsTimestamps() const override;
    /**
     * @brief Timestamp slots available, or 0 when unsupported.
     * @return [unsigned] Slot count; 0 when unsupported.
     */
    unsigned timestampCapacity() const override;
    /**
     * @brief Writes timestamp query @p index into the recording command buffer.
     * @param[in] index [unsigned] Timestamp slot to write; below timestampCapacity().
     * @note `eAllCommands` makes the timestamp follow everything submitted so far, which
     *       brackets a kernel rather than only its dispatch call.
     */
    void recordTimestamp( unsigned index ) override;
    /**
     * @brief True while the plan command buffer is being recorded.
     * @return [bool] true during a recording.
     */
    bool planRecording() const override;
    /**
     * @brief Resets the timestamp query pool at the head of a recording.
     * @note Vulkan queries must be reset before they are written, and the reset is itself a
     *       command; doing it here costs one reset per re-record rather than one per submit.
     */
    void resetTimestamps() override;
    /**
     * @brief Reads elapsed times for @p pair_count timestamp pairs starting at @p first.
     * Queries are read without `eWait` because the caller has already synchronised, so a
     * query that was never written does not block the solver thread. @p out_us always ends with
     * @p pair_count entries: a pair whose end precedes its start stays 0.0, and any non-success
     * query read (including `eNotReady`) or missing timestamp support leaves every entry 0.0.
     * @param[in] first [unsigned] First timestamp slot of the first pair.
     * @param[in] pair_count [unsigned] Number of consecutive (start, stop) pairs to read.
     * @param[out] out_us [std::vector<double>&] Resized to @p pair_count; elapsed microseconds per pair, 0.0 where unresolved.
     */
    void resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) override;

   private:
    struct Impl; ///< Holds VK::Context, the kernel runtime and the plan command buffer.
    std::unique_ptr<Impl> impl_; ///< the pimpl instance
};

}
