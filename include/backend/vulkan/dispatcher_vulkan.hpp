#pragma once

// DispatcherVulkan — the Vulkan realization of the backend-neutral Dispatcher.
//
// Fully implemented: the device context (VK::Context), the memory handle
// (BufferVulkan), the device FFT (FFTVulkan on VkFFT), the SPIR-V kernel runtime
// (KernelRuntimeVulkan + the vk_kernel_program launch path), the plan verbs
// (a single reusable command buffer, the Vulkan counterpart of the captured CUDA
// graph), the reductions and the halo transfers. The reductions and halo
// transfers are inherited from Dispatcher, not overridden.
//
// HOST-COMPILER SAFE and deliberately Vulkan-header free: it is included by
// source/backend/dispatcher_factory.cpp, which the host compiler builds even in
// a Vulkan-only configuration. The Vulkan state (the context, the plan command
// buffer, the kernel runtime) therefore lives behind a pimpl.

#include <memory>
#include <string>
#include <utility>

#include "backend/dispatcher.hpp"

namespace PHOENIX {

class DispatcherVulkan final : public Dispatcher {
   public:
    explicit DispatcherVulkan( Solver& solver );
    ~DispatcherVulkan() override;

    void invalidate() override;

    std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) override;
    std::unique_ptr<Compute::Device::FFT> getFFT() override;
    std::unique_ptr<Autotuner> makeAutotuner() override;
    std::unique_ptr<Compute::Device::RNG> getRNG() override;

    // NOTE: the reduction verbs are NOT overridden here — they are
    // backend-neutral on Dispatcher (source/backend/dispatcher.cpp). Vulkan
    // only supplies the Buffer they run on, through getBuffer().

    void haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem, const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;
    void fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem, const HaloTransferGeometry& geometry, StreamHandle stream = nullptr ) override;

   protected:
    void beginPlanRecord() override;
    void endPlanRecord() override;
    void replayPlan() override;
    void teardownPlan() override;
    StreamHandle planStream() override;
    bool planRecorded() const override;
    void synchronizeDevice() override;

    bool supportsTimestamps() const override;
    unsigned timestampCapacity() const override;
    void recordTimestamp( unsigned index ) override;
    bool planRecording() const override;
    void resetTimestamps() override;
    void resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) override;

   private:
    // Holds VK::Context (and the kernel runtime + plan command buffer).
    // Pimpl because this header must not pull vulkan.hpp into the host-compiled
    // dispatcher factory — see the file comment.
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace PHOENIX
