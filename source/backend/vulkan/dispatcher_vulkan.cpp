// DispatcherVulkan (see the header for the implemented surface).
// The plan verbs record into a single reusable command buffer (the Vulkan
// counterpart of the captured CUDA graph); the reductions and halo transfers are
// the shared backend-neutral implementations.

#include "backend/vulkan/dispatcher_vulkan.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "backend/autotuner.hpp"
#include "backend/vulkan/autotuner_vulkan.hpp"
#include "backend/vulkan/buffer_vulkan.hpp"
#include "backend/vulkan/fft_vulkan.hpp"
#include "backend/vulkan/kernel_runtime_vulkan.hpp"
#include "backend/rng_philox.hpp"
#include "backend/vulkan/vk_context.hpp"
#include "solver/solver_access.hpp"

namespace PHOENIX {

// The context is created with the dispatcher: it is the Vulkan equivalent of
// "select the CUDA device", and every other Vulkan object needs it. Constructing
// it here (rather than lazily) means an unusable device is reported during
// solver construction instead of midway through the first step.
// The plan: ONE primary command buffer, recorded when the solver's sequence
// changes and re-submitted every iteration — the Vulkan counterpart of the
// captured CUDA graph.
//
// Its own command pool (rather than the context's) because it needs
// eResetCommandBuffer: re-recording on a parameter change resets this buffer in
// place, which a pool without that flag forbids.
struct DispatcherVulkan::Impl {
    explicit Impl( const VK::ContextCreateInfo& create_info ) : context( create_info ) {}

    VK::Context context;

    vk::raii::CommandPool pool = nullptr;
    vk::raii::CommandBuffer command = nullptr;
    vk::raii::Fence fence = nullptr;

    // Timestamp queries, written into the plan command buffer. Vulkan's
    // counterpart of CUDA's captured event nodes: the recorded buffer
    // re-timestamps itself on every submit.
    vk::raii::QueryPool timestamps = nullptr;
    // Nanoseconds per timestamp tick, from VkPhysicalDeviceLimits. 0 when the
    // compute queue cannot timestamp at all, which disables the feature rather
    // than reporting nonsense.
    double timestamp_period_ns = 0.0;

    void ensureTimestampPool( unsigned capacity ) {
        if ( *timestamps ) return;
        const auto props = context.physicalDevice().getProperties();
        timestamp_period_ns = double( props.limits.timestampPeriod );

        // timestampValidBits == 0 on the compute family means the queue cannot
        // write timestamps at all; the pool would be created but every result
        // meaningless.
        const auto families = context.physicalDevice().getQueueFamilyProperties();
        const uint32_t f = context.computeQueueFamily();
        if ( f >= families.size() || families[f].timestampValidBits == 0 ) {
            timestamp_period_ns = 0.0;
            return;
        }

        timestamps = vk::raii::QueryPool(
            context.device(), vk::QueryPoolCreateInfo{ .queryType = vk::QueryType::eTimestamp,
                                                       .queryCount = capacity } );
    }

    bool recorded = false;
    bool recording = false;

    void ensurePlanResources() {
        if ( *pool ) return;
        pool = vk::raii::CommandPool(
            context.device(), vk::CommandPoolCreateInfo{ .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                                         .queueFamilyIndex = context.computeQueueFamily() } );
        vk::raii::CommandBuffers buffers(
            context.device(), vk::CommandBufferAllocateInfo{ .commandPool = *pool,
                                                             .level = vk::CommandBufferLevel::ePrimary,
                                                             .commandBufferCount = 1 } );
        command = std::move( buffers.front() );
        // Created signalled so the first replay's wait returns immediately.
        fence = vk::raii::Fence( context.device(),
                                 vk::FenceCreateInfo{ .flags = vk::FenceCreateFlagBits::eSignaled } );
        // Publish it: Context::oneTimeSubmit() waits on it so an immediate
        // submission is ordered after the asynchronously submitted plan.
        context.setPlanFence( *fence );
    }

    // Blocks until the last submission of the plan has retired. Called before
    // re-recording or destroying it: a command buffer still in flight may not be
    // reset, and its descriptor sets may not be freed.
    void waitIdle() {
        if ( !*fence ) return;
        while ( context.device().waitForFences( { *fence }, VK_TRUE, UINT64_MAX ) == vk::Result::eTimeout ) {}
    }
};

DispatcherVulkan::DispatcherVulkan( Solver& solver )
    : Dispatcher( solver ),
      // `--gpu N` selects the Vulkan device too, not just the CUDA one; without
      // this the picker in the GUI and the capability report would name a device
      // the run then ignored.
      impl_( std::make_unique<Impl>( VK::ContextCreateInfo{ .device_index = solverSystem( solver ).cuda_device } ) ) {
    kernels_ = std::make_unique<KernelRuntimeVulkan>( solver, *this, impl_->context );
}

DispatcherVulkan::~DispatcherVulkan() {
    // Destruction ORDER matters here, and the default would get it wrong.
    //
    // impl_ (which owns VK::Context, and with it the device and the VMA
    // allocator) is a member of THIS class, so it would be destroyed before the
    // base class's kernels_ — leaving the kernel runtime to free its pipelines,
    // descriptor pools and scalar buffers against a device that no longer
    // exists. VMA notices and asserts ("Some allocations were not freed before
    // destruction of this memory block").
    //
    // So everything that allocates from the context is released first, in the
    // reverse order of dependency, and impl_ goes last.
    teardownPlan();
    kernels_.reset();
    // The named-parameter vectors and the reduction scratch are Buffers too, and
    // they live on the BASE class — so they would otherwise be destroyed after
    // this class's impl_.
    params_.reset();
    reduce_scratch_.reset();
    gather_staging_.reset();
    // Drop the context's pointer to the plan fence before impl_ (which owns it)
    // is destroyed.
    impl_->context.setPlanFence( nullptr );
    impl_.reset();
}

void DispatcherVulkan::invalidate() {
    // Mark the recorded plan stale so the next solverSequence re-records it.
    // beginPlanRecord() resets and re-records the command buffer, so no other
    // state has to change here.
    solverMarkParametersDirty( solver_ );
}

std::unique_ptr<Buffer> DispatcherVulkan::getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) {
    return std::make_unique<BufferVulkan>( impl_->context, bytes, flags, name );
}

std::unique_ptr<Autotuner> DispatcherVulkan::makeAutotuner() {
    // Needs the context: the block-size limit comes from the device's probed
    // capabilities, and the timing has to submit on this queue.
    return std::make_unique<AutotunerVulkan>( solver_, impl_->context );
}

long long DispatcherVulkan::fusedSharedMemoryBudget() const {
    const unsigned int bytes = impl_->context.capabilities().max_compute_shared_memory_size;
    // 0 means the probe did not fill it; the conservative static CUDA budget is
    // the safe floor rather than a zero budget no tile could ever fit.
    return bytes > 0 ? static_cast<long long>( bytes ) : 48ll * 1024;
}

std::unique_ptr<Compute::Device::FFT> DispatcherVulkan::getFFT() {
    // Same precision source as FFTCUDA: the run's device-precision ceiling.
    return std::make_unique<FFTVulkan>( impl_->context, solverSystem( solver_ ).precision );
}

std::unique_ptr<Compute::Device::RNG> DispatcherVulkan::getRNG() {
    // Philox only: it is expressed entirely in DSL kernels, and being
    // counter-based it produces the SAME stream as CUDA for a given seed, which
    // is what makes a stochastic run comparable across backends at all. cuRAND
    // is CUDA native and has no Vulkan counterpart.
    return std::make_unique<RngPhilox>( *kernels_, *this, solverSystem( solver_ ).block_size );
}

// The reduction verbs are backend-neutral (Dispatcher::reduceNorm /
// reduceExtrema / reduceSum in source/backend/dispatcher.cpp): the partials live
// in a Buffer from getBuffer(), and the readback is Buffer::copyOut. Vulkan
// supplies nothing reduction-specific. See include/backend/reduce_plan.hpp.

void DispatcherVulkan::haloToFullGrid( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                       const HaloTransferGeometry& geometry, StreamHandle stream ) {
    launchHaloGridTransfer( KernelRuntime::Family::HaloToFull, full_grid, subgrid_ptrs, elem, geometry, stream );
}

void DispatcherVulkan::fullGridToHalos( void* full_grid, void* subgrid_ptrs, DSL::VectorType elem,
                                        const HaloTransferGeometry& geometry, StreamHandle stream ) {
    launchHaloGridTransfer( KernelRuntime::Family::HaloToSubgrid, full_grid, subgrid_ptrs, elem, geometry, stream );
}

void DispatcherVulkan::beginPlanRecord() {
    impl_->ensurePlanResources();
    // The previous recording may still be executing; resetting it under the GPU
    // would be undefined behaviour.
    impl_->waitIdle();
    impl_->command.reset();
    impl_->command.begin( vk::CommandBufferBeginInfo{} );
    impl_->recording = true;
}

void DispatcherVulkan::endPlanRecord() {
    impl_->command.end();
    impl_->recording = false;
    impl_->recorded = true;
    // Mirrors the CUDA path: the plan now reflects the current parameters.
    solverMarkParametersClean( solver_ );
}

void DispatcherVulkan::replayPlan() {
    // Fence-scoped blocking submit — the honest counterpart of CUDA's graph
    // launch. It BLOCKS because there is no safe way to overlap here: the
    // solver re-uploads its per-step parameters through host-visible (mapped)
    // Buffer copies immediately after this, and those buffers are single-
    // buffered, so the previous plan must have finished reading them before the
    // next step overwrites them. (CUDA gets the same ordering for free from the
    // legacy default stream.) submitPlan() resets and submits the fence
    // together, so it is never left reset-and-unsubmitted.
    // The fence is already signalled: the previous replayPlan() ended on a
    // waitForPlan(), and submitPlan() resets and re-signals it. So no wait is
    // needed before submitting — only the one that makes this replay blocking.
    impl_->context.submitPlan( *impl_->command );
    impl_->context.waitForPlan();
}

void DispatcherVulkan::teardownPlan() {
    if ( !impl_->recorded && !*impl_->pool ) return;
    impl_->waitIdle();
    impl_->recorded = false;
    impl_->recording = false;
}

StreamHandle DispatcherVulkan::planStream() {
    // Only while recording: outside a recording the kernel runtime must fall
    // back to its own immediate submission (the non-graph / benchmark path),
    // which a stale command-buffer handle would silently break.
    return impl_->recording ? static_cast<StreamHandle>( static_cast<VkCommandBuffer>( *impl_->command ) ) : nullptr;
}

bool DispatcherVulkan::supportsTimestamps() const {
    impl_->ensureTimestampPool( KernelTiming::kMaxTimestampSlots );
    return impl_->timestamp_period_ns > 0.0;
}

unsigned DispatcherVulkan::timestampCapacity() const {
    return supportsTimestamps() ? KernelTiming::kMaxTimestampSlots : 0u;
}

bool DispatcherVulkan::planRecording() const {
    return impl_->recording;
}

void DispatcherVulkan::resetTimestamps() {
    const StreamHandle stream = planStream();
    if ( !stream || !supportsTimestamps() ) return;
    // Vulkan queries MUST be reset before they are written, and the reset is
    // itself a command. Doing it at the head of the recording means one reset
    // per re-record rather than one per submit.
    const vk::CommandBuffer cmd( static_cast<VkCommandBuffer>( stream ) );
    cmd.resetQueryPool( *impl_->timestamps, 0, KernelTiming::kMaxTimestampSlots );
}

void DispatcherVulkan::recordTimestamp( unsigned index ) {
    const StreamHandle stream = planStream();
    if ( !stream || index >= KernelTiming::kMaxTimestampSlots || !supportsTimestamps() ) return;
    const vk::CommandBuffer cmd( static_cast<VkCommandBuffer>( stream ) );
    // eAllCommands: the timestamp is written once everything previously
    // submitted has completed, which is what brackets a kernel rather than just
    // its dispatch call.
    cmd.writeTimestamp2( vk::PipelineStageFlagBits2::eAllCommands, *impl_->timestamps, index );
}

void DispatcherVulkan::resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) {
    out_us.assign( pair_count, 0.0 );
    if ( pair_count == 0 || !supportsTimestamps() ) return;

    const unsigned begin = 2u * first;
    if ( begin >= KernelTiming::kMaxTimestampSlots ) return;
    const unsigned needed = std::min( 2u * pair_count, KernelTiming::kMaxTimestampSlots - begin );
    // Returns a ResultValue: the vector is allocated by vulkan-hpp, not written
    // into one we supply. No eWait flag — the caller has already synchronized,
    // so eNotReady here means a query was never written and the sample is
    // dropped rather than blocking the solver thread on it.
    const auto results = impl_->timestamps.getResults<std::uint64_t>(
        begin, needed, needed * sizeof( std::uint64_t ), sizeof( std::uint64_t ),
        vk::QueryResultFlagBits::e64 );
    if ( results.result != vk::Result::eSuccess ) return;
    const std::vector<std::uint64_t>& ticks = results.value;

    for ( unsigned i = 0; i < pair_count; ++i ) {
        const unsigned a = 2 * i, b = 2 * i + 1;
        if ( b >= ticks.size() || ticks[b] < ticks[a] ) continue;
        out_us[i] = double( ticks[b] - ticks[a] ) * impl_->timestamp_period_ns / 1000.0;
    }
}

void DispatcherVulkan::synchronizeDevice() {
    // The immediate launch path already submits and waits, so nothing is
    // normally outstanding — but a recorded plan replay is fenced separately,
    // and waiting on the queue covers both without tracking which it was.
    impl_->context.computeQueue().waitIdle();
}

bool DispatcherVulkan::planRecorded() const {
    return impl_->recorded;
}

} // namespace PHOENIX
