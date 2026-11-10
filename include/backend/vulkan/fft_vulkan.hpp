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
 * @brief VkFFT backend of the device-FFT abstraction.
 */
/**
 * @brief VkFFT backend of the device-FFT abstraction.
 * One VkFFTApplication per transform shape, created lazily and destroyed with the backend. Both
 * directions stay unnormalised as in cuFFT and FFTW, so a round trip scales by N, which the SSFM
 * and the FFT filter already compensate for; the plan precision follows the ceiling. All VkFFT
 * state lives behind a pimpl.
 */
class FFTVulkan final : public Compute::Device::FFT {
   public:
    /**
     * @brief Constructs the backend in @p context; @p ceiling selects the plan precision.
     * @param[in,out] context [VK::Context&] TODO
     * @param[in] ceiling [DSL::PrecisionCeiling] TODO
     */
    FFTVulkan( VK::Context& context, DSL::PrecisionCeiling ceiling );
    /**
     * @brief Destroys every cached plan.
     */
    ~FFTVulkan() override;

    /**
     * @brief Non-copyable: owns the VkFFT application state.
     */
    FFTVulkan( const FFTVulkan& ) = delete;
    /**
     * @brief Non-copyable: owns the VkFFT application state.
     * @return [FFTVulkan&] TODO
     */
    FFTVulkan& operator=( const FFTVulkan& ) = delete;

    /**
     * @brief In-place 1-D transform of @p n elements at @p data.
     * @param[in,out] data [void*] A VK_KHR_buffer_device_address carried in a void*, resolved to {VkBuffer, byte
     * offset} through VK::AllocationRegistry; an address no live allocation owns throws.
     * @param[in] n [Type::uint32] TODO
     * @param[in] dir [Direction] TODO
     * @throws std::runtime_error TODO
     */
    void transform_1d( void* data, Type::uint32 n, Direction dir ) override;
    /**
     * @brief 2-D transform of an n0 x n1 grid from @p in to @p out, both device addresses.
     * @param[in,out] in [void*] TODO
     * @param[in,out] out [void*] TODO
     * @param[in] n0 [Type::uint32] TODO
     * @param[in] n1 [Type::uint32] TODO
     * @param[in] dir [Direction] TODO
     * @throws std::runtime_error TODO
     */
    void transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir ) override;

    /**
     * @brief Number of live cached plans; for the standalone plan-reuse test.
     * @return [std::size_t] TODO
     */
    std::size_t planCount() const;

   private:
    struct Impl; ///< pimpl holding all VkFFT state
    std::unique_ptr<Impl> impl_; ///< the pimpl instance
};

}
