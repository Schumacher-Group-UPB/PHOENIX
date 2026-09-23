#pragma once

/**
 * @file dispatcher_vulkan.hpp
 * @brief DispatcherVulkan — the Vulkan realization of the backend-neutral
 *        Dispatcher.
 *
 * Owns the device context (VK::Context), the memory handle (BufferVulkan), the
 * device FFT (FFTVulkan on VkFFT), the SPIR-V kernel runtime (KernelRuntimeVulkan
 * + the vk_kernel_program launch path) and the plan verbs (a single reusable
 * command buffer, the Vulkan counterpart of the captured CUDA graph). The
 * reductions and halo transfers are inherited from Dispatcher, not overridden.
 *
 * HOST-COMPILER SAFE and deliberately Vulkan-header free: it is included by
 * source/backend/dispatcher_factory.cpp, which the host compiler builds even in
 * a Vulkan-only configuration. The Vulkan state (the context, the plan command
 * buffer, the kernel runtime) therefore lives behind a pimpl.
 */

#include <memory>
#include <string>
#include <utility>

#include "backend/dispatcher.hpp"

namespace PHOENIX {

class DispatcherVulkan final : public Dispatcher {
   public:
    /**
     * @brief Construct the Vulkan dispatcher for one solver.
     * @param solver  the solver whose matrices and parameters the step verbs read.
     */
    explicit DispatcherVulkan( Solver& solver );
    /**
     * @brief Virtual destructor; tears down the plan and Vulkan device resources.
     */
    ~DispatcherVulkan() override;

    /**
     * @brief Mark the recorded plan stale so the next solverSequence re-records.
     */
    void invalidate() override;

    /**
     * @brief Create a Vulkan Buffer.
     */
    std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) override;
    /**
     * @brief Create the VkFFT backend of the device-FFT abstraction.
     */
    std::unique_ptr<Compute::Device::FFT> getFFT() override;
    /**
     * @brief Create the Vulkan autotuner (device workgroup limit).
     */
    std::unique_ptr<Autotuner> makeAutotuner() override;

    /**
     * @brief The device's `maxComputeSharedMemorySize`, in bytes.
     *
     * The per-workgroup shared-memory budget the fused-RK tile fit check runs
     * against; falls back to the conservative 48 KiB when the probe returned 0.
     */
    long long fusedSharedMemoryBudget() const override;

    /**
     * @brief Vulkan does not expose a streaming-multiprocessor count: 0 means
     *        "no occupancy constraint" to the fused tile probe.
     */
    int deviceMultiprocessorCount() const override {
        return 0;
    }
    /**
     * @brief Create the Vulkan RNG backend of the device-RNG abstraction.
     */
    std::unique_ptr<Compute::Device::RNG> getRNG() override;

    // The reduction verbs are not overridden here — they are backend-neutral on
    // Dispatcher (source/backend/dispatcher.cpp). Vulkan only supplies the
    // Buffer they run on, through getBuffer().

    /**
     * @brief Gather the per-subgrid buffers into one full grid (DSL kernel).
     */
    void haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem, const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;
    /**
     * @brief Scatter a full grid back into the halo-padded subgrids (DSL kernel).
     */
    void fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem, const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;

   protected:
    /**
     * @brief Begin recording the plan's command buffer.
     */
    void beginPlanRecord() override;
    /**
     * @brief End the recording and make the command buffer replayable.
     */
    void endPlanRecord() override;
    /**
     * @brief Submit the recorded command buffer and block on its fence.
     */
    void replayPlan() override;
    /**
     * @brief Reset the recorded command buffer and its resources.
     */
    void teardownPlan() override;
    /**
     * @brief The command buffer the recorded plan is captured into.
     */
    StreamHandle planStream() override;
    /**
     * @brief Whether a plan has been recorded and is replayable.
     */
    bool planRecorded() const override;
    /**
     * @brief Block until every submission made so far has completed.
     */
    void synchronizeDevice() override;

    /**
     * @brief Vulkan timestamp queries are supported.
     */
    bool supportsTimestamps() const override;
    /**
     * @brief Number of timestamp query slots available.
     */
    unsigned timestampCapacity() const override;
    /**
     * @brief Write timestamp query `index` into the recording command buffer.
     */
    void recordTimestamp( unsigned index ) override;
    /**
     * @brief Whether a recording is in progress.
     */
    bool planRecording() const override;
    /**
     * @brief Reset the timestamp query pool for a fresh recording.
     */
    void resetTimestamps() override;
    /**
     * @brief Read elapsed times for `pair_count` timestamp pairs starting at `first`.
     */
    void resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) override;

   private:
    /**
     * @brief Holds VK::Context (and the kernel runtime + plan command buffer).
     * Pimpl because this header must not pull vulkan.hpp into the host-compiled
     * dispatcher factory — see the file comment.
     */
    struct Impl;
    std::unique_ptr<Impl> impl_; ///< the pimpl instance
};

} // namespace PHOENIX
