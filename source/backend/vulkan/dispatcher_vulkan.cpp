// DispatcherVulkan (see the header for what is and is not implemented).
//
// The verbs that have a real implementation behind them — getBuffer, getFFT —
// are wired; the rest throw one sentence naming themselves, so a premature
// `--backend vulkan` run reports which capability is missing rather than
// crashing or silently producing zeros.

#include "backend/vulkan/dispatcher_vulkan.hpp"

#include <stdexcept>

#include "backend/autotuner.hpp"
#include "backend/vulkan/buffer_vulkan.hpp"
#include "backend/vulkan/fft_vulkan.hpp"
#include "backend/vulkan/kernel_runtime_vulkan.hpp"
#include "backend/vulkan/vk_context.hpp"
#include "solver/solver_access.hpp"

namespace PHOENIX {

namespace {

[[noreturn]] void notImplemented( const char* verb ) {
    throw std::runtime_error( std::string( "DispatcherVulkan::" ) + verb +
                              ": this Vulkan verb is not implemented yet (B234 subplan 21 phase B is in progress; "
                              "the device context, buffers and the VkFFT device FFT exist, the kernel runtime does "
                              "not). Run with --backend cuda." );
}

} // namespace

// The context is created with the dispatcher: it is the Vulkan equivalent of
// "select the CUDA device", and every other Vulkan object needs it. Constructing
// it here (rather than lazily) means an unusable device is reported during
// solver construction instead of midway through the first step.
struct DispatcherVulkan::Impl {
    VK::Context context;
};

DispatcherVulkan::DispatcherVulkan( Solver& solver )
    : Dispatcher( solver ), impl_( std::make_unique<Impl>() ) {
    // The kernel runtime is owned by the base (kernels_), exactly as on CUDA.
    kernels_ = std::make_unique<KernelRuntimeVulkan>( solver, *this, impl_->context );
}

DispatcherVulkan::~DispatcherVulkan() = default;

void DispatcherVulkan::invalidate() {
    notImplemented( "invalidate" );
}

std::unique_ptr<Buffer> DispatcherVulkan::getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) {
    return std::make_unique<BufferVulkan>( impl_->context, bytes, flags, name );
}

std::unique_ptr<Autotuner> DispatcherVulkan::makeAutotuner() {
    // No Vulkan autotuner yet: the sweep times real kernel launches, which needs
    // the kernel runtime this backend still lacks. Null = skip tuning, which is
    // the same best-effort path a failed sweep takes — not an error.
    return nullptr;
}

std::unique_ptr<Compute::Device::FFT> DispatcherVulkan::getFFT() {
    // Same precision source as FFTCUDA: the run's device-precision ceiling.
    return std::make_unique<FFTVulkan>( impl_->context, solverSystem( solver_ ).precision );
}

std::unique_ptr<Compute::Device::RNG> DispatcherVulkan::getRNG() {
    notImplemented( "getRNG" );
}

Type::real DispatcherVulkan::reduceNorm( Buffer&, Type::uint32, DSL::VectorType, Type::uint32 ) {
    notImplemented( "reduceNorm" );
}

std::pair<Type::real, Type::real> DispatcherVulkan::reduceExtrema( Buffer&, Type::uint32, DSL::VectorType, Type::uint32 ) {
    notImplemented( "reduceExtrema" );
}

Type::complex DispatcherVulkan::reduceSum( Buffer&, Type::uint32, DSL::VectorType, Type::uint32 ) {
    notImplemented( "reduceSum" );
}

void DispatcherVulkan::haloToFullGrid( void*, void*, DSL::VectorType, const HaloTransferGeometry&, StreamHandle ) {
    notImplemented( "haloToFullGrid" );
}

void DispatcherVulkan::fullGridToHalos( void*, void*, DSL::VectorType, const HaloTransferGeometry&, StreamHandle ) {
    notImplemented( "fullGridToHalos" );
}

void DispatcherVulkan::beginPlanRecord() {
    notImplemented( "beginPlanRecord" );
}

void DispatcherVulkan::endPlanRecord() {
    notImplemented( "endPlanRecord" );
}

void DispatcherVulkan::replayPlan() {
    notImplemented( "replayPlan" );
}

void DispatcherVulkan::teardownPlan() {
    notImplemented( "teardownPlan" );
}

StreamHandle DispatcherVulkan::planStream() {
    return nullptr;
}

bool DispatcherVulkan::planRecorded() const {
    return false;
}

} // namespace PHOENIX
