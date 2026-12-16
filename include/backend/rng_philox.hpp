#pragma once

/**
 * @file rng_philox.hpp
 * @brief Backend-neutral counter-based Philox RNG, expressed in DSL kernels.
 *
 * A backend with a native generator subclasses this and overrides generateNoise(); the
 * correlated-noise pipeline is shared through generateCorrelated.
 */

#include <string>

#include "backend/buffer.hpp"
#include "backend/kernel_runtime.hpp"
#include "compute/device/rng.hpp"
#include "core/types.hpp"
#include "dsl/kernel_format.hpp"
#include "solver/tagged_device_buffer.hpp"

#include <algorithm>
#include "backend/dispatcher.hpp"
#include "kernel/philox.hpp"

namespace PHOENIX {

class Dispatcher;

/**
 * @brief Counter-based Philox RNG, expressed entirely in DSL kernels.
 * @note The (seed, step) pair fully determines the stream, so a saved project restores the
 * mid-run position exactly and every backend produces the same noise.
 */
class RngPhilox : public Compute::Device::RNG {
   public:
    /**
     * @brief Constructs the Philox engine around a kernel runtime, dispatcher and block size.
     * @param[in,out] kernels [KernelRuntime&] Kernel runtime the fills are launched through.
     * @param[in,out] dispatcher [Dispatcher&] Dispatcher that supplies the scratch buffer.
     * @param[in] block_size [Type::uint32] Threads per block for every fill launch.
     */
    RngPhilox( KernelRuntime& kernels, Dispatcher& dispatcher, Type::uint32 block_size )
        : kernels_( kernels ), dispatcher_( dispatcher ), block_size_( block_size ) {}

    /**
     * @brief Resets the stream to @p seed and restarts the step counter.
     * @param[in] seed [Type::uint32] Philox key for the restarted stream.
     */
    void reseed( Type::uint32 seed ) override;
    /**
     * @brief Fills @p buffer with white or correlated noise at the requested amplitude.
     * @param[in,out] buffer [void*] Device address of the field to fill.
     * @param[in] count [Type::uint32] Number of elements to fill.
     * @param[in] elem [DSL::VectorType] Element type of the field.
     * @param[in] real_amp [Type::real] Real-part amplitude.
     * @param[in] imag_amp [Type::real] Imaginary-part amplitude.
     * @param[in] req [const Compute::Device::NoiseRequest&] Noise type, grid dimensions, correlation length and spacing.
     */
    void generateNoise( void* buffer, Type::uint32 count, DSL::VectorType elem,
                        Type::real real_amp, Type::real imag_amp,
                        const Compute::Device::NoiseRequest& req ) override;

    /**
     * @brief The current device step counter.
     * @return [std::uint64_t] Step counter value.
     */
    std::uint64_t deviceStep() const override { return step_; }
    /**
     * @brief Restores the device step counter, for resuming a saved run.
     * @param[in] step [std::uint64_t] Step counter to restore; truncated to 32 bits.
     */
    void setDeviceStep( std::uint64_t step ) override { step_ = static_cast<Type::uint32>( step ); }

    /**
     * @brief The current seed.
     * @return [Type::uint32] Seed in use.
     */
    Type::uint32 seed() const { return seed_; }
    /**
     * @brief The current step counter.
     * @return [Type::uint32] Steps generated since the last reseed.
     */
    Type::uint32 step() const { return step_; }

   protected:
    /**
     * @brief Launches one Philox fill over @p buffer with the current seed and counter.
     * @param[in,out] buffer [void*] Device address of the field to fill.
     * @param[in] count [Type::uint32] Number of elements to fill.
     * @param[in] real_amp [Type::real] Real-part amplitude.
     * @param[in] imag_amp [Type::real] Imaginary-part amplitude.
     * @param[in] prefix [const std::string&] Kernel-name stem used for cache and timing attribution.
     * @param[in] gaussian [bool] true for unit normals, false for uniform values.
     */
    void launchPhiloxFill( void* buffer, Type::uint32 count, Type::real real_amp,
                           Type::real imag_amp, const std::string& prefix, bool gaussian );
    /**
     * @brief One separable Gaussian convolution pass; @p axis 0 is horizontal, 1 vertical.
     * @param[in] in [void*] Device address of the source field; only read.
     * @param[in,out] out [void*] Device address of the destination field; must differ from @p in.
     * @param[in] req [const Compute::Device::NoiseRequest&] Grid dimensions of the field.
     * @param[in] sigma [Type::real] Standard deviation of the Gaussian kernel in cells.
     * @param[in] axis [int] Convolution direction, 0 horizontal, 1 vertical.
     * @param[in] prefix [const char*] Kernel-name stem used for cache and timing attribution.
     */
    void launchNoiseConvolve( void* in, void* out, const Compute::Device::NoiseRequest& req,
                              Type::real sigma, int axis, const char* prefix );
    /**
     * @brief Scales a noise field by independent real and imaginary factors.
     * @param[in,out] buffer [void*] Device address of the field to scale.
     * @param[in] count [Type::uint32] Number of elements to fill.
     * @param[in] real_scale [Type::real] Factor applied to the real part.
     * @param[in] imag_scale [Type::real] Factor applied to the imaginary part.
     */
    void launchNoiseScale( void* buffer, Type::uint32 count, Type::real real_scale, Type::real imag_scale );

    /**
     * @brief Correlated noise: white field, separable Gaussian convolution, rescale.
     * @tparam WhiteFn Callable with the signature `void( void*, Type::real, Type::real )`.
     * @param[in,out] buffer [void*] Device address of the field to fill.
     * @param[in] count [Type::uint32] Number of elements to fill.
     * @param[in] elem [DSL::VectorType] Element type of the field.
     * @param[in] real_amp [Type::real] Real-part amplitude.
     * @param[in] imag_amp [Type::real] Imaginary-part amplitude.
     * @param[in] req [const Compute::Device::NoiseRequest&] Noise type, grid dimensions, correlation length and spacing.
     * @param[in] white [WhiteFn&&] Fills the destination with unit normals; the only engine-specific part,
     * which is why it is a parameter rather than a virtual.
     */
    template <typename WhiteFn>
    void generateCorrelated( void* buffer, Type::uint32 count, DSL::VectorType elem,
                             Type::real real_amp, Type::real imag_amp,
                             const Compute::Device::NoiseRequest& req, WhiteFn&& white );

    /**
     * @brief Fills @p buffer according to the requested noise spectrum and advances the counter.
     * The Philox kernels resolve their buffer type at the run's precision ceiling, which is exactly
     * @p elem, so the void* buffer is bound without a cast.
     * @param[in,out] buffer [void*] Device address of the field to fill.
     * @param[in] count [Type::uint32] Number of elements to fill.
     * @param[in] elem [DSL::VectorType] Element type of the field.
     * @param[in] real_amp [Type::real] Real-part amplitude.
     * @param[in] imag_amp [Type::real] Imaginary-part amplitude.
     * @param[in] req [const Compute::Device::NoiseRequest&] Noise type, grid dimensions, correlation length and spacing.
     */
    void generatePhilox( void* buffer, Type::uint32 count, DSL::VectorType elem,
                         Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req );

    KernelRuntime& kernels_; ///< the DSL kernel runtime the fills launch through
    Dispatcher& dispatcher_; ///< the dispatcher the scratch buffer comes from
    Type::uint32 block_size_; ///< the solver's launch block size
    Type::uint32 seed_ = 0; ///< current seed
    Type::uint32 step_ = 0; ///< current step counter

    TaggedDeviceBuffer scratch_; ///< Scratch for the horizontal convolution pass; element type follows the run ceiling.
};

template <typename WhiteFn>
/**
 * @brief White field -> separable Gaussian convolution -> rescale to @p real_amp / @p imag_amp.
 * Defined here rather than in a .cu because both engines instantiate it with their own fill,
 * and a template definition in one translation unit is invisible to the other.
 * @tparam WhiteFn Callable with the signature `void( void*, Type::real, Type::real )`.
 * @param[in,out] buffer [void*] Device address of the field to fill.
 * @param[in] count [Type::uint32] Number of elements to fill.
 * @param[in] elem [DSL::VectorType] Element type of the field.
 * @param[in] real_amp [Type::real] Real-part amplitude.
 * @param[in] imag_amp [Type::real] Imaginary-part amplitude.
 * @param[in] req [const Compute::Device::NoiseRequest&] Noise type, grid dimensions, correlation length and spacing.
 * @param[in] white [WhiteFn&&] Fills the destination with unit normals at the given amplitudes.
 * @note Correlation lengths below half a pixel fall back to plain Gaussian, matching the host RNG.
 */
inline void RngPhilox::generateCorrelated( void* buffer, Type::uint32 count, DSL::VectorType elem,
                                  Type::real real_amp, Type::real imag_amp,
                                  const Compute::Device::NoiseRequest& req, WhiteFn&& white ) {
    const Type::real sx = req.correlation_length / req.dx;
    const Type::real sy = req.correlation_length / req.dy;

    if ( sx < Type::real( 0.5 ) && sy < Type::real( 0.5 ) ) {
        white( buffer, real_amp, imag_amp );
        return;
    }

    const Type::real csx = std::max( Type::real( 0.5 ), sx );
    const Type::real csy = std::max( Type::real( 0.5 ), sy );
    const Type::real gain = Rng::gaussianKernelGain( csx ) * Rng::gaussianKernelGain( csy );

    if ( !scratch_.devicePtr() || scratch_.count() != count || scratch_.elem() != elem )
        scratch_.construct( dispatcher_, elem, count, "rng_scratch", BufferPersistence::PersistentDevice );

    white( buffer, Type::real( 1 ), Type::real( 1 ) );
    launchNoiseConvolve( buffer, scratch_.devicePtr(), req, csx, 0, "noise_conv_h" );
    launchNoiseConvolve( scratch_.devicePtr(), buffer, req, csy, 1, "noise_conv_v" );
    launchNoiseScale( buffer, count, real_amp / gain, imag_amp / gain );
}

}
