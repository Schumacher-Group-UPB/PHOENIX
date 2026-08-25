#pragma once

// DispatcherVulkan — partially implemented.
//
// B234 subplan 21 phase B lands the Vulkan backend in pieces. Working today:
// the device context (VK::Context), the memory handle (BufferVulkan, so
// `getBuffer`) and the device FFT (FFTVulkan on VkFFT, so `getFFT`) — all three
// exercised by PHOENIX_vulkan_test / PHOENIX_vulkan_fft_test. NOT yet present:
// the kernel runtime (SPIR-V JIT, pipelines, descriptor sets) and therefore the
// plan verbs, the reductions and the halo transfers, which still throw a
// sentence naming themselves rather than crashing or silently producing zeros.
//
// HOST-COMPILER SAFE and deliberately Vulkan-header free: it is included by
// source/backend/dispatcher_factory.cu, which nvcc compiles. The Vulkan state
// (the context) therefore lives behind a pimpl.

#include <memory>
#include <string>
#include <utility>

#include "backend/dispatcher.hpp"
#include "backend/reduce_plan.hpp"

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

    Type::real reduceNorm( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) override;
    std::pair<Type::real, Type::real> reduceExtrema( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) override;
    Type::complex reduceSum( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset = 0 ) override;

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
    // The two reduction passes: shared by all three reduce verbs, which differ
    // only in the plan they build and in how they decode the result.
    void runReducePasses( const Reduce::Plan& plan, void* base, Type::uint32 count );

    // Holds VK::Context (and, later, the kernel runtime + plan command buffer).
    // Pimpl because this header must not pull vulkan.hpp into the nvcc-compiled
    // dispatcher factory — see the file comment.
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace PHOENIX
