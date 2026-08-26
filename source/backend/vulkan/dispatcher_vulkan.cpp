// DispatcherVulkan (see the header for what is and is not implemented).
//
// The verbs that have a real implementation behind them — getBuffer, getFFT —
// are wired; the rest throw one sentence naming themselves, so a premature
// `--backend vulkan` run reports which capability is missing rather than
// crashing or silently producing zeros.

#include "backend/vulkan/dispatcher_vulkan.hpp"

#include <cstdint>
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "backend/autotuner.hpp"
#include "backend/vulkan/autotuner_vulkan.hpp"
#include "backend/vulkan/buffer_vulkan.hpp"
#include "backend/vulkan/fft_vulkan.hpp"
#include "backend/vulkan/kernel_runtime_vulkan.hpp"
#include "backend/reduce_plan.hpp"
#include "backend/rng_philox.hpp"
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

    // Reduction partials, grown on demand and reused (one dispatcher per solver
    // thread, and the reductions are host-serialized).
    std::unique_ptr<Buffer> reduce_scratch;
    std::size_t reduce_scratch_bytes = 0;

    void ensureReduceScratch( Dispatcher& dispatcher, std::size_t bytes ) {
        if ( reduce_scratch && reduce_scratch_bytes >= bytes ) return;
        reduce_scratch = dispatcher.getBuffer( bytes, BufferPersistence::PersistentDevice, "vk_reduce_scratch" );
        reduce_scratch->devicePtr(); // force the allocation so the address is live
        reduce_scratch_bytes = bytes;
    }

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
    // The kernel runtime is owned by the base (kernels_), exactly as on CUDA.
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
    // The named-parameter vectors are Buffers too, and they live on the BASE
    // class — so they would otherwise be destroyed after this class's impl_.
    params_.reset();
    impl_->reduce_scratch.reset();
    impl_.reset();
}

void DispatcherVulkan::invalidate() {
    notImplemented( "invalidate" );
}

std::unique_ptr<Buffer> DispatcherVulkan::getBuffer( size_t bytes, BufferPersistence flags, const std::string& name ) {
    return std::make_unique<BufferVulkan>( impl_->context, bytes, flags, name );
}

std::unique_ptr<Autotuner> DispatcherVulkan::makeAutotuner() {
    // Needs the context: the block-size limit comes from the device's probed
    // capabilities, and the timing has to submit on this queue.
    return std::make_unique<AutotunerVulkan>( solver_, impl_->context );
}

std::unique_ptr<Compute::Device::FFT> DispatcherVulkan::getFFT() {
    // Same precision source as FFTCUDA: the run's device-precision ceiling.
    return std::make_unique<FFTVulkan>( impl_->context, solverSystem( solver_ ).precision );
}

std::unique_ptr<Compute::Device::RNG> DispatcherVulkan::getRNG() {
    // Philox only, and that costs nothing: it is expressed entirely in DSL
    // kernels, so it works the moment kernels launch. Being counter-based it
    // also produces the SAME stream as CUDA for a given seed, which is what
    // makes a stochastic run comparable across backends at all (D-15). cuRAND is
    // CUDA native and has no Vulkan counterpart.
    return std::make_unique<RngPhilox>( *kernels_, *this, solverSystem( solver_ ).block_size );
}

// ------------------------------------------------------------------------ //
// ---- Reductions -------------------------------------------------------- //
//
// The two-pass structure, the kernels and the launch shapes all come from the
// neutral Reduce::makePlan, exactly as on CUDA. Only the ends differ: the
// partials live in a BufferVulkan, and the result comes back through copyOut()
// instead of cudaMemcpy.
// ------------------------------------------------------------------------ //

namespace {

// Decodes one device real (already copied into host bytes) as a double.
// fp16 is unpacked by hand because there is no host half type here; refusing it
// instead would quietly narrow which precisions this backend can run.
double readReal( const void* bytes, DSL::VectorType elem ) {
    switch ( elem ) {
        case DSL::VectorType::Float64: {
            double v;
            std::memcpy( &v, bytes, sizeof( v ) );
            return v;
        }
        case DSL::VectorType::Float32: {
            float v;
            std::memcpy( &v, bytes, sizeof( v ) );
            return double( v );
        }
        case DSL::VectorType::Float16: {
            std::uint16_t h;
            std::memcpy( &h, bytes, sizeof( h ) );
            const std::uint32_t sign = std::uint32_t( h >> 15 ) << 31;
            const std::uint32_t exp = ( h >> 10 ) & 0x1Fu;
            const std::uint32_t man = h & 0x3FFu;
            std::uint32_t bits;
            if ( exp == 0 )
                bits = man == 0 ? sign : sign | ( ( 127u - 15u + 1u ) << 23 ) | ( man << 13 );
            else if ( exp == 0x1Fu )
                bits = sign | 0x7F800000u | ( man << 13 );
            else
                bits = sign | ( ( exp + 127u - 15u ) << 23 ) | ( man << 13 );
            float v;
            std::memcpy( &v, &bits, sizeof( v ) );
            return double( v );
        }
        default:
            throw std::runtime_error( std::string( "DispatcherVulkan: reduction readback for element type " ) +
                                      DSL::vectorTypeName( elem ) + " is not a real type" );
    }
}

// The real component type a reduction of `elem` accumulates in.
DSL::VectorType realOf( DSL::VectorType elem ) {
    switch ( elem ) {
        case DSL::VectorType::Complex64: return DSL::VectorType::Float64;
        case DSL::VectorType::Complex32: return DSL::VectorType::Float32;
        default: return elem;
    }
}

} // namespace

void DispatcherVulkan::runReducePasses( const Reduce::Plan& plan, void* base, Type::uint32 count ) {
    impl_->ensureReduceScratch( *this, Reduce::scratchBytes( count ) );
    void* partials = reinterpret_cast<void*>( impl_->reduce_scratch->deviceAddress() );

    KernelRuntime::MatrixBindings mb;
    mb.emplace( "data", DSL::SlangBuffer{ base, count } );
    mb.emplace( "partials", DSL::SlangBuffer{ partials, plan.num_blocks } );
    kernels_->launch( plan.blocks, mb, 0, plan.pass1, "reduce", 0, nullptr );

    // Pass 2 folds the partials in place (out aliases partials), as on CUDA.
    KernelRuntime::MatrixBindings fm;
    fm.emplace( "partials", DSL::SlangBuffer{ partials, plan.num_blocks } );
    fm.emplace( "out", DSL::SlangBuffer{ partials, plan.num_blocks } );
    kernels_->launch( plan.finish, fm, 0, plan.pass2, "reduce", 0, nullptr );

    // The callers read the partials on the HOST immediately after this returns.
    // Both passes went through the immediate launch path, which submits and
    // waits, so this is normally redundant -- but the readback's safety must not
    // rest on that. The scratch buffer is small enough to land in host-visible
    // memory, where copyOut is a bare memcpy with no implicit wait of its own,
    // and a pipelined plan submission may still be in flight besides.
    synchronizeDevice();
}

Type::real DispatcherVulkan::reduceNorm( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset ) {
    if ( count == 0 ) return Type::real( 0 );
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() +
                                          static_cast<std::uint64_t>( offset ) * DSL::vectorTypeSize( elem ) );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Norm ), base, count );

    const DSL::VectorType acc = realOf( elem ); // |x|^2 partials are always real
    std::vector<std::uint8_t> bytes( DSL::vectorTypeSize( acc ) );
    impl_->reduce_scratch->copyOut( 0, bytes.size(), bytes.data() );
    return Type::real( readReal( bytes.data(), acc ) );
}

std::pair<Type::real, Type::real> DispatcherVulkan::reduceExtrema( Buffer& buffer, Type::uint32 count,
                                                                   DSL::VectorType elem, Type::uint32 offset ) {
    if ( count == 0 )
        return { std::numeric_limits<Type::real>::max(), std::numeric_limits<Type::real>::lowest() };
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() +
                                          static_cast<std::uint64_t>( offset ) * DSL::vectorTypeSize( elem ) );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Extrema ), base, count );

    // MinMax is a flat pair of consecutive reals (partials[0] = lo, [1] = hi).
    const DSL::VectorType acc = realOf( elem );
    const std::size_t sz = DSL::vectorTypeSize( acc );
    std::vector<std::uint8_t> bytes( 2 * sz );
    impl_->reduce_scratch->copyOut( 0, bytes.size(), bytes.data() );
    return { Type::real( readReal( bytes.data(), acc ) ), Type::real( readReal( bytes.data() + sz, acc ) ) };
}

Type::complex DispatcherVulkan::reduceSum( Buffer& buffer, Type::uint32 count, DSL::VectorType elem, Type::uint32 offset ) {
    if ( count == 0 ) return Type::complex( 0, 0 );
    void* base = reinterpret_cast<void*>( buffer.deviceAddress() +
                                          static_cast<std::uint64_t>( offset ) * DSL::vectorTypeSize( elem ) );
    runReducePasses( Reduce::makePlan( elem, count, Reduce::Kind::Sum ), base, count );

    const bool is_complex = Reduce::elemFamily( elem ) == KernelRuntime::Elem::Complex;
    const DSL::VectorType acc = realOf( elem );
    const std::size_t sz = DSL::vectorTypeSize( acc );
    std::vector<std::uint8_t> bytes( ( is_complex ? 2 : 1 ) * sz );
    impl_->reduce_scratch->copyOut( 0, bytes.size(), bytes.data() );
    const double re = readReal( bytes.data(), acc );
    const double im = is_complex ? readReal( bytes.data() + sz, acc ) : 0.0;
    return Type::complex( Type::real( re ), Type::real( im ) );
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
    // Submit and wait. CUDA can launch its graph asynchronously because the
    // reductions that follow run on the legacy default stream and are therefore
    // ordered against it for free; Vulkan has no such implicit ordering, and the
    // solver reads reduction results on the host each step, so the honest
    // equivalent is to complete the plan before returning.
    impl_->waitIdle();
    impl_->context.device().resetFences( { *impl_->fence } );
    const vk::CommandBuffer cmd = *impl_->command;
    const vk::SubmitInfo submit{ .commandBufferCount = 1, .pCommandBuffers = &cmd };
    impl_->context.computeQueue().submit( { submit }, *impl_->fence );
    impl_->waitIdle();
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

// ---- per-kernel timing (see Dispatcher for the design) ------------------- //

namespace {
// Matches the CUDA ceiling; two slots per timed launch.
constexpr unsigned kMaxTimestamps = 8192;
} // namespace

bool DispatcherVulkan::supportsTimestamps() const {
    impl_->ensureTimestampPool( kMaxTimestamps );
    return impl_->timestamp_period_ns > 0.0;
}

unsigned DispatcherVulkan::timestampCapacity() const {
    return supportsTimestamps() ? kMaxTimestamps : 0u;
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
    cmd.resetQueryPool( *impl_->timestamps, 0, kMaxTimestamps );
}

void DispatcherVulkan::recordTimestamp( unsigned index ) {
    const StreamHandle stream = planStream();
    if ( !stream || index >= kMaxTimestamps || !supportsTimestamps() ) return;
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
    if ( begin >= kMaxTimestamps ) return;
    const unsigned needed = std::min( 2u * pair_count, kMaxTimestamps - begin );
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
