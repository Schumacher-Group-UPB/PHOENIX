#pragma once

#include <cstddef>
#include <memory>

#include "compute/device/fft.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX::VK {
class Context;
}

namespace PHOENIX {

/**
 * @file fft_vulkan.hpp
 * @brief VkFFT backend of the device-FFT abstraction — the Vulkan sibling of
 *        FFTCUDA, and deliberately the same shape: one VkFFTApplication per
 *        transform shape, created lazily on first use and destroyed on
 *        destruction, never one per call.
 *
 * The plan TYPE follows the runtime device-precision ceiling (--precision),
 * exactly as in FFTCUDA: complex32 -> VkFFT single, complex64 -> VkFFT
 * doublePrecision. Complex has no fp16 in the DSL catalog, so a fp16 ceiling
 * still runs single precision.
 *
 * SCALING: VkFFT's `normalize` is left at its default 0, which makes both
 * directions unnormalized — identical to cuFFT (and to FFTW). A round trip
 * therefore scales by N in both backends, which is what the SSFM and the FFT
 * filter already compensate for. Setting normalize=1 would divide the inverse
 * by N and silently change the physics.
 *
 * All VkFFT state lives behind a pimpl: vkFFT.h is a large single-header
 * library that drags in glslang, and no PHOENIX translation unit other than
 * fft_vulkan.cpp has any business seeing it.
 */
class FFTVulkan final : public Compute::Device::FFT {
   public:
    /**
     * @brief Construct the VkFFT backend.
     * @param context  the Vulkan context the transforms run in.
     * @param ceiling  the runtime device-precision ceiling; selects the plan type.
     */
    FFTVulkan( VK::Context& context, DSL::PrecisionCeiling ceiling );
    /**
     * @brief Virtual destructor; destroys every cached plan.
     */
    ~FFTVulkan() override;

    /**
     * @brief Non-copyable: owns the VkFFT application state.
     */
    FFTVulkan( const FFTVulkan& ) = delete;
    /**
     * @brief Non-copyable: owns the VkFFT application state.
     */
    FFTVulkan& operator=( const FFTVulkan& ) = delete;

    /**
     * @brief In-place 1-D transform of `n` elements. `data` is a
     * VK_KHR_buffer_device_address carried in a void*, as the neutral interface
     * requires; it is resolved back to {VkBuffer, byte offset} through
     * VK::AllocationRegistry. An address that does not belong to a live
     * BufferVulkan allocation throws.
     */
    void transform_1d( void* data, Type::uint32 n, Direction dir ) override;
    /**
     * @brief 2-D transform of an n0 x n1 grid from `in` to `out`; `in`/`out` are
     * device addresses resolved as in transform_1d.
     */
    void transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir ) override;

    /**
     * @brief Number of live cached plans. Exists for the standalone test, which has to
     * prove that a repeated shape reuses its plan rather than building a new one.
     */
    std::size_t planCount() const;

   private:
    struct Impl; ///< pimpl holding all VkFFT state
    std::unique_ptr<Impl> impl_; ///< the pimpl instance
};

} // namespace PHOENIX
