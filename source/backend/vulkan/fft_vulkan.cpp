/**
 * @file fft_vulkan.cpp
 * @brief VkFFT plans, plan cache and transform submission.
 */

#include "backend/vulkan/fft_vulkan.hpp"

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

/**
 * @brief VkFFT's `inverse` flag for @p dir.
 * Anything but exactly 1 means forward, and forward is exp(-i...): the same sense as
 * CUFFT_FORWARD and FFTW_FORWARD, so the backends stay interchangeable with no
 * conjugation.
 * @param[in] dir [Compute::Device::FFT::Direction] Transform direction.
 * @return [int] 1 for an inverse transform, 0 for forward.
 */
int vkfftInverseFlag( Compute::Device::FFT::Direction dir ) {
    return dir == Compute::Device::FFT::Direction::inverse ? 1 : -1;
}

/**
 * @brief Bytes per complex sample under @p ceiling.
 * Complex has no fp16 in the DSL catalog, so an fp16 ceiling still stores
 * single-precision complex, matching the FFTCUDA rule that maps fp16 onto CUFFT_C2C.
 * @param[in] ceiling [DSL::PrecisionCeiling] Precision ceiling; fp64 selects double-precision complex.
 * @return [std::size_t] Bytes per complex sample.
 */
std::size_t complexSize( DSL::PrecisionCeiling ceiling ) {
    return ceiling == DSL::PrecisionCeiling::FP64 ? 2 * sizeof( double ) : 2 * sizeof( float );
}

/**
 * @brief Aborts the run when @p result is not VKFFT_SUCCESS.
 * @param[in] result [VkFFTResult] VkFFT result code; VKFFT_SUCCESS is a no-op.
 * @param[in] what [const char*] Description of the failed operation, included in the message.
 */
void checkVkFFT( VkFFTResult result, const char* what ) {
    if ( result == VKFFT_SUCCESS )
        return;
    std::ostringstream message;
    message << what << ": " << getVkFFTErrorString( result ) << " (VkFFT code " << (int)result << ")";
    fatal( message.str() );
}

}

/**
 * @brief One cached VkFFT application plus the storage its pointers refer to.
 * Every field VkFFT keeps a pointer to lives here, because `initializeVkFFT` stores
 * `bufferSize` and `buffer` as pointers into caller memory. The buffer slot alternates
 * rather than being overwritten: VkFFTCheckUpdateBufferSet decides whether to rewrite
 * the descriptor set by comparing the launch parameter pointer, not the handle it
 * holds, so a stable slot would keep the previous buffer bound. Two slots make the
 * pointer differ exactly when the buffer differs, and stay identical otherwise.
 */
struct Plan {
    VkFFTApplication app = {}; ///< The VkFFT application; pointers into this Plan stay valid for its lifetime.
    pfUINT buffer_bytes = 0; ///< `configuration.bufferSize` points at this

    std::array<VkBuffer, 2> buffer_slots = { VK_NULL_HANDLE, VK_NULL_HANDLE }; ///< Alternating buffer handle slots whose addresses are handed to VkFFT.
    int active_slot = 0; ///< Index into buffer_slots of the slot currently bound.
    VkBuffer bound_buffer = VK_NULL_HANDLE; ///< Buffer last bound, used to detect a changed destination.

    /**
     * @brief Destroys the VkFFT application.
     */
    ~Plan() {
        deleteVkFFT( &app );
    }

    /**
     * @brief Creates an empty plan; the application is built by Impl::getPlan().
     */
    Plan() = default;
    /**
     * @brief Non-copyable: owns the VkFFT application.
     */
    Plan( const Plan& ) = delete;
    /**
     * @brief Non-copyable: owns the VkFFT application.
     * @return [Plan&] Never returns; the operator is deleted.
     */
    Plan& operator=( const Plan& ) = delete;
};

/**
 * @brief Identity of a cached plan.
 * Precision and the addressable byte span are part of the key because both are baked
 * into the compiled shaders: `doublePrecision` selects the kernel type and
 * `bufferSize` fixes the descriptor range. The span is `offset + transform bytes`, so
 * a transform at offset 0 yields exactly one plan per shape. A transform recorded into the plan
 * command buffer additionally keys on its destination buffer: VkFFT rewrites the plan's descriptor
 * set when the bound buffer changes, which would invalidate every recorded command that uses it.
 */
struct PlanKey {
    int rank = 1; ///< Transform dimensionality, 1 or 2.
    Type::uint32 n0 = 0; ///< Extent of the slow (row) dimension; the length for rank 1.
    Type::uint32 n1 = 0; ///< Extent of the fast (column) dimension; 0 for rank 1.
    int double_precision = 0; ///< 1 for double precision, 0 for single.
    std::uint64_t buffer_bytes = 0; ///< Addressable byte span of the bound buffer, offset included.
    VkBuffer target = VK_NULL_HANDLE; ///< Destination buffer of a recorded transform; null for an eager one.

    /**
     * @brief Orders keys for the plan map.
     * @param[in] other [const PlanKey&] Key to compare against.
     * @return [bool] true when this key sorts before @p other.
     */
    bool operator<( const PlanKey& other ) const {
        return std::tie( rank, n0, n1, double_precision, buffer_bytes, target ) <
               std::tie( other.rank, other.n0, other.n1, other.double_precision, other.buffer_bytes, other.target );
    }
};

/**
 * @brief Pimpl holding every VkFFT object and plan.
 */
struct FFTVulkan::Impl {
    /**
     * @brief Captures the device objects VkFFT needs and creates its private pool and fence.
     * VkFFT keeps pointers to the device objects for the application's lifetime, so it
     * cannot be handed the temporaries a vk::raii accessor returns; these members are
     * that stable storage. The pool and fence are VkFFT's own, used for the twiddle and
     * Rader LUT uploads it performs while building a plan, because VK::Context exposes
     * only oneTimeSubmit and not its pool.
     * @param[in,out] context [VK::Context&] Context whose device objects are captured; must outlive the Impl.
     * @param[in] ceiling [DSL::PrecisionCeiling] Precision ceiling selecting plan precision.
     */
    Impl( VK::Context& context, DSL::PrecisionCeiling ceiling )
        : context( context ),
          ceiling( ceiling ),
          physical_device( *context.physicalDevice() ),
          device( *context.device() ),
          queue( *context.computeQueue() ),
          command_pool( context.device(),
                        vk::CommandPoolCreateInfo{ .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer, .queueFamilyIndex = context.computeQueueFamily() } ),
          fence( context.device(), vk::FenceCreateInfo{} ) {
        raw_command_pool = *command_pool;
        raw_fence = *fence;
    }

    VK::Context& context; ///< Context whose device objects VkFFT uses.
    DSL::PrecisionCeiling ceiling; ///< Precision ceiling of every plan.

    VkPhysicalDevice physical_device = VK_NULL_HANDLE; ///< Raw physical device handle VkFFT points at.
    VkDevice device = VK_NULL_HANDLE; ///< Raw device handle VkFFT points at.
    VkQueue queue = VK_NULL_HANDLE; ///< Raw compute queue handle VkFFT points at.

    vk::raii::CommandPool command_pool; ///< Command pool VkFFT records its LUT uploads into.
    vk::raii::Fence fence; ///< Fence VkFFT waits on for those uploads.
    VkCommandPool raw_command_pool = VK_NULL_HANDLE; ///< Raw handle of command_pool, stable storage for VkFFT.
    VkFence raw_fence = VK_NULL_HANDLE; ///< Raw handle of fence, stable storage for VkFFT.

    std::map<PlanKey, std::unique_ptr<Plan>> plans; ///< plans are heap-held so their addresses stay fixed

    Plan& getPlan( int rank, Type::uint32 n0, Type::uint32 n1, std::uint64_t buffer_bytes, VkBuffer target = VK_NULL_HANDLE );
    void append( VkCommandBuffer command, const VK::BufferSlice& in, const VK::BufferSlice& out, std::size_t transform_bytes, Plan& plan,
                 Compute::Device::FFT::Direction dir, bool recorded );
    void run( const VK::BufferSlice& in, const VK::BufferSlice& out, std::size_t transform_bytes, Plan& plan,
              Compute::Device::FFT::Direction dir );
};

/**
 * @brief Returns the cached plan for a shape, building it on first use.
 * VkFFT's `size[]` is WHD-ordered, so `size[0]` is the contiguous axis; the neutral
 * interface takes `(n0, n1)` row-major with n1 contiguous, and the two axes swap here.
 * A swap the wrong way round transposes the spectrum silently on every non-square grid.
 * `normalize` stays 0 to match cuFFT and FFTW, which normalise neither direction; the
 * SSFM and the FFT filter apply their own 1/N, so enabling it would double-divide.
 * `buffer` is left null and supplied per launch, which lets one plan serve every matrix
 * of that shape.
 * @param[in] rank [int] Transform dimensionality, 1 or 2.
 * @param[in] n0 [Type::uint32] Extent of the slow (row) dimension; the length for rank 1.
 * @param[in] n1 [Type::uint32] Extent of the fast (column) dimension; unused for rank 1.
 * @param[in] buffer_bytes [std::uint64_t] Addressable byte span of the bound buffer, offset included.
 * @param[in] target [VkBuffer] Destination buffer for a plan that is recorded into a command buffer, which
 * then gets a private plan; null for the shared eager plan.
 * @return [Plan&] Cached or newly built plan; the reference stays valid for the Impl's lifetime.
 */
Plan& FFTVulkan::Impl::getPlan( int rank, Type::uint32 n0, Type::uint32 n1, std::uint64_t buffer_bytes, VkBuffer target ) {
    const int double_precision = ( ceiling == DSL::PrecisionCeiling::FP64 ) ? 1 : 0;
    const PlanKey key{ rank, n0, n1, double_precision, buffer_bytes, target };

    if ( const auto it = plans.find( key ); it != plans.end() )
        return *it->second;

    auto plan = std::make_unique<Plan>();
    plan->buffer_bytes = (pfUINT)buffer_bytes;

    VkFFTConfiguration configuration = {};
    configuration.FFTdim = (pfUINT)rank;
    if ( rank == 1 ) {
        configuration.size[0] = n0;
    } else {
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
    configuration.specifyOffsetsAtLaunch = 1;

    configuration.doublePrecision = (pfUINT)double_precision;

    configuration.normalize = 0;

    checkVkFFT( initializeVkFFT( &plan->app, configuration ), "Error Creating Vulkan FFT Plan" );

    Plan& stored = *plan;
    plans.emplace( key, std::move( plan ) );
    return stored;
}

/**
 * @brief Appends one transform to @p command.
 * VkFFT transforms in place, so an out-of-place call copies the input into the destination first and
 * then transforms it: the input stays untouched, at the cost of one device-side copy that the plan
 * cache is not duplicated for. Rebinding happens only when the buffer changed, keeping the pointer
 * identity stable otherwise. A recorded transform is not alone in its command buffer, so it opens
 * with the dependency on the preceding launches; the barrier after it is the next launch's own.
 * @param[in] command [VkCommandBuffer] Command buffer in the recording state.
 * @param[in] in [const VK::BufferSlice&] Source allocation slice.
 * @param[in] out [const VK::BufferSlice&] Destination allocation slice; the transform result lands here.
 * @param[in] transform_bytes [std::size_t] Bytes of one transform, used for the out-of-place copy.
 * @param[in,out] plan [Plan&] Plan whose buffer slots are rebound when @p out changed.
 * @param[in] dir [Compute::Device::FFT::Direction] Transform direction.
 * @param[in] recorded [bool] true when @p command is the long-lived plan buffer, so the leading barrier is needed.
 */
void FFTVulkan::Impl::append( VkCommandBuffer command, const VK::BufferSlice& in, const VK::BufferSlice& out, std::size_t transform_bytes,
                              Plan& plan, Compute::Device::FFT::Direction dir, bool recorded ) {
    const bool out_of_place = ( in.buffer != out.buffer ) or ( in.offset != out.offset );

    if ( out.buffer != plan.bound_buffer ) {
        plan.active_slot = 1 - plan.active_slot;
        plan.buffer_slots[plan.active_slot] = out.buffer;
        plan.bound_buffer = out.buffer;
    }

    const vk::CommandBuffer cmd( command );
    const auto barrier = [&]( vk::PipelineStageFlagBits2 src_stage, vk::AccessFlags2 src_access, vk::PipelineStageFlagBits2 dst_stage,
                              vk::AccessFlags2 dst_access ) {
        const vk::MemoryBarrier2 memory{ .srcStageMask = src_stage, .srcAccessMask = src_access, .dstStageMask = dst_stage, .dstAccessMask = dst_access };
        cmd.pipelineBarrier2( vk::DependencyInfo{ .memoryBarrierCount = 1, .pMemoryBarriers = &memory } );
    };

    if ( out_of_place ) {
        if ( recorded )
            barrier( vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite, vk::PipelineStageFlagBits2::eCopy,
                     vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite );
        const vk::BufferCopy region{ .srcOffset = in.offset, .dstOffset = out.offset, .size = transform_bytes };
        cmd.copyBuffer( in.buffer, out.buffer, region );
        barrier( vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite, vk::PipelineStageFlagBits2::eComputeShader,
                 vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite );
    } else if ( recorded ) {
        barrier( vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite, vk::PipelineStageFlagBits2::eComputeShader,
                 vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite );
    }

    VkFFTLaunchParams launch = {};
    launch.commandBuffer = &command;
    launch.buffer = &plan.buffer_slots[plan.active_slot];
    launch.bufferOffset = (pfUINT)out.offset;

    checkVkFFT( VkFFTAppend( &plan.app, vkfftInverseFlag( dir ), &launch ), "Vulkan FFT Exec" );
}

/**
 * @brief Records and submits one eager transform, blocking until it retires.
 * The submit is blocking so the call sites see the same completion semantics as FFTCUDA on the
 * default stream; none of them carries a stream or event to wait on.
 * @param[in] in [const VK::BufferSlice&] Source allocation slice.
 * @param[in] out [const VK::BufferSlice&] Destination allocation slice; the transform result lands here.
 * @param[in] transform_bytes [std::size_t] Bytes of one transform, used for the out-of-place copy.
 * @param[in,out] plan [Plan&] Plan whose buffer slots are rebound when @p out changed.
 * @param[in] dir [Compute::Device::FFT::Direction] Transform direction.
 */
void FFTVulkan::Impl::run( const VK::BufferSlice& in, const VK::BufferSlice& out, std::size_t transform_bytes, Plan& plan,
                           Compute::Device::FFT::Direction dir ) {
    context.oneTimeSubmit( [&]( const vk::raii::CommandBuffer& command_buffer ) {
        append( *command_buffer, in, out, transform_bytes, plan, dir, false );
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
    impl_->run( slice, slice, transform_bytes, plan, dir );
}

void FFTVulkan::transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir, StreamHandle stream ) {
    auto& registry = VK::AllocationRegistry::instance();
    const VK::BufferSlice in_slice = registry.resolve( (vk::DeviceAddress)reinterpret_cast<std::uintptr_t>( in ), "Vulkan FFT (2D input)" );
    const VK::BufferSlice out_slice = registry.resolve( (vk::DeviceAddress)reinterpret_cast<std::uintptr_t>( out ), "Vulkan FFT (2D output)" );

    const std::size_t transform_bytes = (std::size_t)n0 * (std::size_t)n1 * complexSize( impl_->ceiling );
    if ( in_slice.remaining < transform_bytes or out_slice.remaining < transform_bytes )
        throw std::runtime_error( "Vulkan FFT (2D): an allocation holds fewer bytes than the transform needs." );

    const std::uint64_t span = out_slice.offset + transform_bytes;
    if ( stream ) {
        Plan& plan = impl_->getPlan( 2, n0, n1, span, out_slice.buffer );
        impl_->append( static_cast<VkCommandBuffer>( stream ), in_slice, out_slice, transform_bytes, plan, dir, true );
        return;
    }
    Plan& plan = impl_->getPlan( 2, n0, n1, span );
    impl_->run( in_slice, out_slice, transform_bytes, plan, dir );
}

void FFTVulkan::prepare_2d( void*, void* out, Type::uint32 n0, Type::uint32 n1 ) {
    const VK::BufferSlice out_slice =
        VK::AllocationRegistry::instance().resolve( (vk::DeviceAddress)reinterpret_cast<std::uintptr_t>( out ), "Vulkan FFT (2D output)" );
    impl_->getPlan( 2, n0, n1, out_slice.offset + (std::size_t)n0 * (std::size_t)n1 * complexSize( impl_->ceiling ), out_slice.buffer );
}

}
