/**
 * @file dispatcher_vulkan.cpp
 * @brief Vulkan dispatcher: one recorded plan command buffer plus device-backed resources.
 *
 * The reduction and halo verbs are the shared backend-neutral implementations.
 */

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

/**
 * @brief The Vulkan state behind the dispatcher.
 * The context is constructed with the dispatcher rather than lazily, so an unusable
 * device is reported during solver construction instead of midway through the first
 * step. The plan is one primary command buffer, re-recorded when the solver sequence
 * changes and re-submitted every iteration; it sits in its own pool because resetting
 * it in place needs `eResetCommandBuffer`.
 */
struct DispatcherVulkan::Impl {
    /**
     * @brief Creates the Vulkan context from @p create_info.
     * @param[in] create_info [const VK::ContextCreateInfo&] Device selection hints and validation setting.
     */
    explicit Impl( const VK::ContextCreateInfo& create_info ) : context( create_info ) {}

    VK::Context context; ///< Device, queue and allocator the dispatcher runs on.

    vk::raii::CommandPool pool = nullptr; ///< Pool the plan command buffer is allocated from.
    vk::raii::CommandBuffer command = nullptr; ///< Primary command buffer holding the recorded plan.
    vk::raii::Fence fence = nullptr; ///< Signalled when the last submitted plan has retired.

    vk::raii::QueryPool timestamps = nullptr; ///< Timestamp query pool; null until ensureTimestampPool().
    double timestamp_period_ns = 0.0; ///< nanoseconds per tick; 0 disables timestamping

    /**
     * @brief Creates the timestamp query pool for @p capacity if it does not exist.
     * A compute family with `timestampValidBits == 0` cannot write timestamps, so the
     * pool is left uncreated and the period stays 0 rather than yielding meaningless
     * results.
     * @param[in] capacity [unsigned] Number of query slots.
     */
    void ensureTimestampPool( unsigned capacity ) {
        if ( *timestamps ) return;
        const auto props = context.physicalDevice().getProperties();
        timestamp_period_ns = double( props.limits.timestampPeriod );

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

    bool recorded = false; ///< true once a plan has been recorded and is replayable.
    bool recording = false; ///< true while the plan command buffer is being recorded.

    /**
     * @brief Creates the plan pool, command buffer and fence on first use.
     * The fence starts signalled so the first replay's wait returns at once, and it is
     * published to the context, whose oneTimeSubmit() waits on it to order an immediate
     * submission after an asynchronously submitted plan.
     */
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
        fence = vk::raii::Fence( context.device(),
                                 vk::FenceCreateInfo{ .flags = vk::FenceCreateFlagBits::eSignaled } );
        context.setPlanFence( *fence );
    }

    /**
     * @brief Blocks until the last plan submission has retired.
     * Required before re-recording or destroying the plan: a command buffer still in
     * flight may not be reset, and its descriptor sets may not be freed.
     */
    void waitIdle() {
        if ( !*fence ) return;
        while ( context.device().waitForFences( { *fence }, VK_TRUE, UINT64_MAX ) == vk::Result::eTimeout ) {}
    }
};

DispatcherVulkan::DispatcherVulkan( Solver& solver )
    : Dispatcher( solver ),
      impl_( std::make_unique<Impl>( VK::ContextCreateInfo{ .device_index = solverSystem( solver ).cuda_device } ) ) {
    kernels_ = std::make_unique<KernelRuntimeVulkan>( solver, *this, impl_->context );
}

DispatcherVulkan::~DispatcherVulkan() {
    teardownPlan();
    kernels_.reset();
    params_.reset();
    reduce_scratch_.reset();
    error_scratch_.reset();
    gather_staging_.reset();
    impl_->context.setPlanFence( nullptr );
    impl_.reset();
}

void DispatcherVulkan::invalidate() {
    solverMarkParametersDirty( solver_ );
}

std::unique_ptr<Buffer> DispatcherVulkan::getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) {
    return std::make_unique<BufferVulkan>( impl_->context, bytes, flags, name );
}

std::unique_ptr<Autotuner> DispatcherVulkan::makeAutotuner() {
    return std::make_unique<AutotunerVulkan>( solver_, impl_->context );
}

long long DispatcherVulkan::fusedSharedMemoryBudget() const {
    const unsigned int bytes = impl_->context.capabilities().max_compute_shared_memory_size;
    return bytes > 0 ? static_cast<long long>( bytes ) : 48ll * 1024;
}

std::unique_ptr<Compute::Device::FFT> DispatcherVulkan::getFFT() {
    return std::make_unique<FFTVulkan>( impl_->context, solverSystem( solver_ ).precision );
}

std::unique_ptr<Compute::Device::RNG> DispatcherVulkan::getRNG() {
    return std::make_unique<RngPhilox>( *kernels_, *this, solverSystem( solver_ ).block_size );
}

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
    impl_->waitIdle();
    impl_->command.reset();
    impl_->command.begin( vk::CommandBufferBeginInfo{} );
    impl_->recording = true;
}

void DispatcherVulkan::endPlanRecord() {
    impl_->command.end();
    impl_->recording = false;
    impl_->recorded = true;
    solverMarkParametersClean( solver_ );
}

void DispatcherVulkan::replayPlan() {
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
    const vk::CommandBuffer cmd( static_cast<VkCommandBuffer>( stream ) );
    cmd.resetQueryPool( *impl_->timestamps, 0, KernelTiming::kMaxTimestampSlots );
}

void DispatcherVulkan::recordTimestamp( unsigned index ) {
    const StreamHandle stream = planStream();
    if ( !stream || index >= KernelTiming::kMaxTimestampSlots || !supportsTimestamps() ) return;
    const vk::CommandBuffer cmd( static_cast<VkCommandBuffer>( stream ) );
    cmd.writeTimestamp2( vk::PipelineStageFlagBits2::eAllCommands, *impl_->timestamps, index );
}

void DispatcherVulkan::resolveTimestampPairs( unsigned first, unsigned pair_count, std::vector<double>& out_us ) {
    out_us.assign( pair_count, 0.0 );
    if ( pair_count == 0 || !supportsTimestamps() ) return;

    const unsigned begin = 2u * first;
    if ( begin >= KernelTiming::kMaxTimestampSlots ) return;
    const unsigned needed = std::min( 2u * pair_count, KernelTiming::kMaxTimestampSlots - begin );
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
    impl_->context.computeQueue().waitIdle();
}

bool DispatcherVulkan::planRecorded() const {
    return impl_->recorded;
}

}

