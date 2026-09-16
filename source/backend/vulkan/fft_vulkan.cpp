#include "backend/vulkan/fft_vulkan.hpp"

// vk_common.hpp FIRST: it fixes the volk -> vulkan.hpp -> VMA include order for
// the whole backend, and volk must be seen before anything else pulls in
// vulkan.h. vkFFT.h includes <vulkan/vulkan.h> itself, so without this its
// vk* calls would resolve against prototypes that VK_NO_PROTOTYPES removed
// instead of against volk's runtime-loaded function pointers.
#include "backend/vulkan/vk_common.hpp"

#include <vkFFT.h>

#include <array>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "backend/vulkan/vk_allocation_registry.hpp"
#include "backend/vulkan/vk_context.hpp"
#include "misc/commandline_io.hpp"

namespace PHOENIX {

namespace {

// VkFFT's own sign convention: VkFFTAppend takes `inverse`, and anything that
// is not exactly 1 means forward. Forward is exp(-i...) — the same sense as
// CUFFT_FORWARD and FFTW_FORWARD, which is why no conjugation is needed to keep
// the Vulkan and CUDA backends interchangeable.
int vkfftInverseFlag( Compute::Device::FFT::Direction dir ) {
    return dir == Compute::Device::FFT::Direction::inverse ? 1 : -1;
}

// Bytes per complex sample under the runtime precision ceiling. Complex has no
// fp16 in the DSL catalog, so a fp16 ceiling still stores single-precision
// complex — identical to the FFTCUDA rule that maps fp16 onto CUFFT_C2C.
std::size_t complexSize( DSL::PrecisionCeiling ceiling ) {
    return ceiling == DSL::PrecisionCeiling::FP64 ? 2 * sizeof( double ) : 2 * sizeof( float );
}

void checkVkFFT( VkFFTResult result, const char* what ) {
    if ( result == VKFFT_SUCCESS )
        return;
    std::ostringstream message;
    message << what << ": " << getVkFFTErrorString( result ) << " (VkFFT code " << (int)result << ")";
    fatal( message.str() );
}

} // namespace

// One cached plan. Everything VkFFT keeps a POINTER to (rather than a copy of)
// has to live here so it outlives initializeVkFFT — VkFFTConfiguration stores
// `bufferSize` and `buffer` as pointers into caller memory.
struct Plan {
    VkFFTApplication app = {};
    pfUINT buffer_bytes = 0; // configuration.bufferSize points at this

    // The VkBuffer handed to VkFFTAppend. Two slots, not one, because
    // VkFFTCheckUpdateBufferSet decides whether to rewrite the descriptor set
    // by comparing the launch parameter POINTER against the one it stored, not
    // the handle behind it. A single stable slot whose contents we mutate would
    // therefore keep the previous buffer bound. Alternating slots on every
    // change makes the pointer differ exactly when the buffer differs — and
    // stay identical when it does not, so a repeat launch costs no descriptor
    // update.
    std::array<VkBuffer, 2> buffer_slots = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    int active_slot = 0;
    VkBuffer bound_buffer = VK_NULL_HANDLE;

    ~Plan() {
        deleteVkFFT( &app );
    }

    Plan() = default;
    Plan( const Plan& ) = delete;
    Plan& operator=( const Plan& ) = delete;
};

// Plan cache key. The precision and the addressable byte span are part of it
// because both are baked into the compiled shaders: VkFFT's `doublePrecision`
// selects the kernel type, and `bufferSize` fixes the descriptor range. The
// byte span is `offset + transform bytes`, so a transform at offset 0 (every
// current PHOENIX matrix) yields exactly one plan per shape.
struct PlanKey {
    int rank = 1;
    Type::uint32 n0 = 0;
    Type::uint32 n1 = 0;
    int double_precision = 0;
    std::uint64_t buffer_bytes = 0;

    bool operator<( const PlanKey& other ) const {
        return std::tie( rank, n0, n1, double_precision, buffer_bytes ) <
               std::tie( other.rank, other.n0, other.n1, other.double_precision, other.buffer_bytes );
    }
};

struct FFTVulkan::Impl {
    Impl( VK::Context& context, DSL::PrecisionCeiling ceiling )
        : context( context ),
          ceiling( ceiling ),
          // VkFFT takes POINTERS to the device objects and keeps them for the
          // application's lifetime, so it cannot be handed the temporaries that
          // vk::raii accessors return. These members are that stable storage.
          physical_device( *context.physicalDevice() ),
          device( *context.device() ),
          queue( *context.computeQueue() ),
          // VkFFT needs a command pool and a fence of its own for the staging
          // transfers it performs while building a plan (twiddle/Rader LUT
          // uploads). They are created here rather than borrowed from
          // VK::Context because the context deliberately exposes only
          // oneTimeSubmit, not its pool.
          command_pool( context.device(),
                        vk::CommandPoolCreateInfo{ .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer, .queueFamilyIndex = context.computeQueueFamily() } ),
          fence( context.device(), vk::FenceCreateInfo{} ) {
        raw_command_pool = *command_pool;
        raw_fence = *fence;
    }

    VK::Context& context;
    DSL::PrecisionCeiling ceiling;

    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;

    vk::raii::CommandPool command_pool;
    vk::raii::Fence fence;
    VkCommandPool raw_command_pool = VK_NULL_HANDLE;
    VkFence raw_fence = VK_NULL_HANDLE;

    // unique_ptr, so a Plan's address (and therefore the pointers VkFFT holds
    // into it) survives every later insertion into the map.
    std::map<PlanKey, std::unique_ptr<Plan>> plans;

    Plan& getPlan( int rank, Type::uint32 n0, Type::uint32 n1, std::uint64_t buffer_bytes );
    void run( VkFFTApplication& app, const VK::BufferSlice& in, const VK::BufferSlice& out, std::size_t transform_bytes, Plan& plan,
              Compute::Device::FFT::Direction dir );
};

Plan& FFTVulkan::Impl::getPlan( int rank, Type::uint32 n0, Type::uint32 n1, std::uint64_t buffer_bytes ) {
    const int double_precision = ( ceiling == DSL::PrecisionCeiling::FP64 ) ? 1 : 0;
    const PlanKey key{ rank, n0, n1, double_precision, buffer_bytes };

    if ( const auto it = plans.find( key ); it != plans.end() )
        return *it->second;

    auto plan = std::make_unique<Plan>();
    plan->buffer_bytes = (pfUINT)buffer_bytes;

    VkFFTConfiguration configuration = {};
    configuration.FFTdim = (pfUINT)rank;
    if ( rank == 1 ) {
        configuration.size[0] = n0;
    } else {
        // VkFFT's size[] is WHD-ordered: size[0] is the CONTIGUOUS axis. The
        // neutral interface (and cuFFT's cufftPlan2d, and FFTW's
        // fftw_plan_dft_2d) take (n0, n1) row-major with n1 contiguous, so the
        // two axes swap here. Getting this backwards transposes the spectrum
        // silently on every non-square grid.
        configuration.size[0] = n1;
        configuration.size[1] = n0;
    }

    configuration.physicalDevice = &physical_device;
    configuration.device = &device;
    configuration.queue = &queue;
    configuration.commandPool = &raw_command_pool;
    configuration.fence = &raw_fence;

    configuration.bufferNum = 1;
    configuration.bufferSize = &plan->buffer_bytes;
    // configuration.buffer is deliberately left null: the buffer is supplied per
    // launch through VkFFTLaunchParams, which is what lets one plan serve every
    // matrix of that shape (wavefunction/fft, plus/minus).
    configuration.specifyOffsetsAtLaunch = 1;

    configuration.doublePrecision = (pfUINT)double_precision;

    // NORMALIZATION: left at 0 on purpose. VkFFT's normalize=1 divides the
    // INVERSE transform by N; cuFFT (and FFTW) normalize neither direction, so
    // matching cuFFT means leaving this off. The SSFM and the FFT filter both
    // rescale by 1/N themselves, and flipping this would double-divide.
    configuration.normalize = 0;

    checkVkFFT( initializeVkFFT( &plan->app, configuration ), "Error Creating Vulkan FFT Plan" );

    Plan& stored = *plan;
    plans.emplace( key, std::move( plan ) );
    return stored;
}

void FFTVulkan::Impl::run( VkFFTApplication& app, const VK::BufferSlice& in, const VK::BufferSlice& out, std::size_t transform_bytes, Plan& plan,
                           Compute::Device::FFT::Direction dir ) {
    const bool out_of_place = ( in.buffer != out.buffer ) or ( in.offset != out.offset );

    // Rebind only when the buffer actually changed; see Plan::buffer_slots.
    if ( out.buffer != plan.bound_buffer ) {
        plan.active_slot = 1 - plan.active_slot;
        plan.buffer_slots[plan.active_slot] = out.buffer;
        plan.bound_buffer = out.buffer;
    }

    // SYNCHRONIZATION: record, submit, and block until the transform retires.
    // That matches what the callers already assume — FFTCUDA runs on the
    // default stream, so every device-FFT call site (SSFM, the FFT filter)
    // treats the transform as complete once the call returns, and none of them
    // carries a stream/event to wait on instead. It is the coarse choice: the
    // finer one is to record the FFT into the dispatcher's plan command buffer
    // alongside the surrounding kernels, and that belongs to the dispatcher
    // once it can record a plan, not here.
    context.oneTimeSubmit( [&]( const vk::raii::CommandBuffer& command_buffer ) {
        VkCommandBuffer raw = *command_buffer;

        if ( out_of_place ) {
            // VkFFT transforms in place on a single buffer. An out-of-place
            // call (the SSFM's wavefunction -> fft buffers) is served by
            // copying the input across first and transforming the destination:
            // same observable result as cuFFT's out-of-place exec, input left
            // untouched, at the cost of one device-side copy. The alternative —
            // VkFFT's isInputFormatted/isOutputFormatted plans — would double
            // the plan cache and bake the buffer roles into each plan.
            const vk::BufferCopy region{ .srcOffset = in.offset, .dstOffset = out.offset, .size = transform_bytes };
            command_buffer.copyBuffer( in.buffer, out.buffer, region );

            // The copy is a transfer write; the FFT's first shader reads it.
            const vk::MemoryBarrier barrier{ .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                                             .dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite };
            command_buffer.pipelineBarrier( vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader, {}, barrier, {}, {} );
        }

        VkFFTLaunchParams launch = {};
        launch.commandBuffer = &raw;
        launch.buffer = &plan.buffer_slots[plan.active_slot];
        launch.bufferOffset = (pfUINT)out.offset;

        checkVkFFT( VkFFTAppend( &app, vkfftInverseFlag( dir ), &launch ), "Vulkan FFT Exec" );
    } );
}

FFTVulkan::FFTVulkan( VK::Context& context, DSL::PrecisionCeiling ceiling ) : impl_( std::make_unique<Impl>( context, ceiling ) ) {
}

FFTVulkan::~FFTVulkan() = default;

std::size_t FFTVulkan::planCount() const {
    return impl_->plans.size();
}

void FFTVulkan::transform_1d( void* data, Type::uint32 n, Direction dir ) {
    auto& registry = VK::AllocationRegistry::instance();
    const auto address = (vk::DeviceAddress)reinterpret_cast<std::uintptr_t>( data );
    const VK::BufferSlice slice = registry.resolve( address, "Vulkan FFT (1D input)" );

    const std::size_t transform_bytes = (std::size_t)n * complexSize( impl_->ceiling );
    if ( slice.remaining < transform_bytes )
        throw std::runtime_error( "Vulkan FFT (1D): the allocation holds fewer bytes than the transform needs." );

    Plan& plan = impl_->getPlan( 1, n, 0, slice.offset + transform_bytes );
    impl_->run( plan.app, slice, slice, transform_bytes, plan, dir );
}

void FFTVulkan::transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir ) {
    auto& registry = VK::AllocationRegistry::instance();
    const VK::BufferSlice in_slice = registry.resolve( (vk::DeviceAddress)reinterpret_cast<std::uintptr_t>( in ), "Vulkan FFT (2D input)" );
    const VK::BufferSlice out_slice = registry.resolve( (vk::DeviceAddress)reinterpret_cast<std::uintptr_t>( out ), "Vulkan FFT (2D output)" );

    const std::size_t transform_bytes = (std::size_t)n0 * (std::size_t)n1 * complexSize( impl_->ceiling );
    if ( in_slice.remaining < transform_bytes or out_slice.remaining < transform_bytes )
        throw std::runtime_error( "Vulkan FFT (2D): an allocation holds fewer bytes than the transform needs." );

    // The plan is keyed on the OUTPUT span: the transform always runs in place
    // on the destination (see Impl::run).
    Plan& plan = impl_->getPlan( 2, n0, n1, out_slice.offset + transform_bytes );
    impl_->run( plan.app, in_slice, out_slice, transform_bytes, plan, dir );
}

} // namespace PHOENIX
