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
 * One VkFFTApplication per transform shape (and, for recorded transforms, per destination buffer), created lazily and destroyed with the backend. Both
 * directions stay unnormalised as in cuFFT and FFTW, so a round trip scales by N, which the SSFM
 * and the FFT filter already compensate for; the plan precision follows the ceiling. All VkFFT
 * state lives behind a pimpl.
 */
class FFTVulkan final : public Compute::Device::FFT {
   public:
    /**
     * @brief Constructs the backend in @p context; @p ceiling selects the plan precision.
     * @param[in,out] context [VK::Context&] Context that owns the device; must outlive the backend.
     * @param[in] ceiling [DSL::PrecisionCeiling] Precision ceiling selecting single- or double-precision plans.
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
     * @return [FFTVulkan&] Never returns; the operator is deleted.
     */
    FFTVulkan& operator=( const FFTVulkan& ) = delete;

    /**
     * @brief In-place 1-D transform of @p n elements at @p data.
     * @param[in,out] data [void*] A VK_KHR_buffer_device_address carried in a void*, resolved to {VkBuffer, byte
     * offset} through VK::AllocationRegistry; an address no live allocation owns throws.
     * @param[in] n [Type::uint32] Number of complex samples.
     * @param[in] dir [Direction] Transform direction.
     * @throws std::runtime_error when the allocation behind @p data holds fewer bytes than the transform needs.
     */
    void transform_1d( void* data, Type::uint32 n, Direction dir ) override;
    /**
     * @brief 2-D transform of an n0 x n1 grid from @p in to @p out, both device addresses.
     * @param[in,out] in [void*] Device address of n0 * n1 complex input samples.
     * @param[in,out] out [void*] Device address of the output; may equal @p in.
     * @param[in] n0 [Type::uint32] Extent of the slow (row) dimension.
     * @param[in] n1 [Type::uint32] Extent of the fast (column) dimension.
     * @param[in] dir [Direction] Transform direction.
     * @param[in] stream [StreamHandle] null to submit and wait; otherwise the plan's VkCommandBuffer, into
     * which the transform is recorded with its own barriers and no submission. A recorded transform
     * uses a plan private to its destination buffer.
     * @throws std::runtime_error when an allocation holds fewer bytes than the transform needs.
     */
    void transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir,
                       StreamHandle stream = nullptr ) override;
    /**
     * @brief Builds the recorded-transform plan for @p out ahead of the recording.
     * @param[in,out] in [void*] Unused: the plan is keyed on the destination only.
     * @param[in,out] out [void*] Device address of the destination, resolved to its buffer.
     * @param[in] n0 [Type::uint32] Extent of the slow (row) dimension.
     * @param[in] n1 [Type::uint32] Extent of the fast (column) dimension.
     */
    void prepare_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1 ) override;

    /**
     * @brief Number of live cached plans; for the standalone plan-reuse test.
     * @return [std::size_t] Number of cached plans.
     */
    std::size_t planCount() const;

   private:
    struct Impl; ///< pimpl holding all VkFFT state
    std::unique_ptr<Impl> impl_; ///< the pimpl instance
};

}
