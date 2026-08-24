#pragma once

// DispatcherVulkan — placeholder.
//
// B234 subplan 21 phase B lands the Vulkan backend in pieces: the context
// (VK::Context) and the memory handle (BufferVulkan) exist and are exercised by
// PHOENIX_vulkan_test, but the kernel runtime (SPIR-V JIT, pipelines,
// descriptor sets) and the compute verbs do not. This class exists so that
// makeDispatcher()'s PHOENIX_BACKEND_VULKAN branch compiles and links, and
// so that `--backend vulkan` fails with a sentence instead of a link error.
//
// HOST-COMPILER SAFE and deliberately Vulkan-header free: it is included by
// source/backend/dispatcher_factory.cu, which nvcc compiles. When the real
// implementation arrives, its Vulkan state goes behind a pimpl for the same
// reason.

#include <memory>
#include <string>
#include <utility>

#include "backend/dispatcher.hpp"

namespace PHOENIX {

class DispatcherVulkan final : public Dispatcher {
   public:
    explicit DispatcherVulkan( Solver& solver ) : Dispatcher( solver ) {}

    void invalidate() override;

    std::unique_ptr<Buffer> getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) override;
    std::unique_ptr<Compute::Device::FFT> getFFT() override;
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
};

} // namespace PHOENIX
