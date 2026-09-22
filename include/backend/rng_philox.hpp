#pragma once

/**
 * @file rng_philox.hpp
 * @brief Backend-neutral counter-based Philox RNG.
 *
 * The whole Philox path is expressed in DSL kernels — the fill, the separable
 * Gaussian convolution for correlated noise, and the rescale — so it is not
 * CUDA-specific in any way and every backend gets it by construction. That is
 * also the point of choosing a counter-based generator: (seed, step) are plain
 * host integers, so the SAME noise stream comes out on every backend, which is
 * what makes cross-backend comparison of stochastic runs meaningful at all.
 *
 * A backend with a native generator (CUDA's cuRAND) subclasses this and
 * overrides generateNoise; the correlated-noise pipeline is shared through
 * generateCorrelated, which takes the white-noise fill as a callable.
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
 *
 * Resumable by construction: the (seed, step) pair fully determines the stream,
 * so a saved project can restore the mid-run position exactly. A backend with a
 * native generator subclasses this and overrides generateNoise().
 */
class RngPhilox : public Compute::Device::RNG {
   public:
    /**
     * @brief Construct the Philox engine.
     * @param kernels     the DSL kernel runtime the noise kernels launch through.
     * @param dispatcher  the dispatcher the scratch buffer is allocated from.
     * @param block_size  the solver's launch block size.
     */
    RngPhilox( KernelRuntime& kernels, Dispatcher& dispatcher, Type::uint32 block_size )
        : kernels_( kernels ), dispatcher_( dispatcher ), block_size_( block_size ) {}

    /**
     * @brief Reset the stream to `seed` and restart the step counter.
     */
    void reseed( Type::uint32 seed ) override;
    /**
     * @brief Fill `buffer` with noise (white or correlated) at the requested amplitude.
     */
    void generateNoise( void* buffer, Type::uint32 count, DSL::VectorType elem,
                        Type::real real_amp, Type::real imag_amp,
                        const Compute::Device::NoiseRequest& req ) override;

    /**
     * @brief The current device step counter.
     */
    std::uint64_t deviceStep() const override { return step_; }
    /**
     * @brief Restore the device step counter (for resuming a saved run).
     */
    void setDeviceStep( std::uint64_t step ) override { step_ = static_cast<Type::uint32>( step ); }

    /**
     * @brief The current seed.
     */
    Type::uint32 seed() const { return seed_; }
    /**
     * @brief The current step counter.
     */
    Type::uint32 step() const { return step_; }

   protected:
    /**
     * @brief The Philox fill itself, and the two shared post-processing passes.
     */
    void launchPhiloxFill( void* buffer, Type::uint32 count, Type::real real_amp,
                           Type::real imag_amp, const std::string& prefix, bool gaussian );
    /**
     * @brief One separable Gaussian convolution pass (`axis`: 0 horizontal, 1 vertical).
     */
    void launchNoiseConvolve( void* in, void* out, const Compute::Device::NoiseRequest& req,
                              Type::real sigma, int axis, const char* prefix );
    /**
     * @brief In-place per-channel rescale of the convolved field.
     */
    void launchNoiseScale( void* buffer, Type::uint32 count, Type::real real_scale, Type::real imag_scale );

    /**
     * @brief Correlated noise: white field -> separable Gaussian convolution ->
     * rescale to the white-noise amplitude. `white(dst, real_amp, imag_amp)`
     * fills with unit normals and is the ONLY engine-specific part, which is
     * why it is a parameter rather than a virtual.
     */
    template <typename WhiteFn>
    void generateCorrelated( void* buffer, Type::uint32 count, DSL::VectorType elem,
                             Type::real real_amp, Type::real imag_amp,
                             const Compute::Device::NoiseRequest& req, WhiteFn&& white );

    /**
     * @brief Philox with the current counters (the default engine's own path).
     */
    void generatePhilox( void* buffer, Type::uint32 count, DSL::VectorType elem,
                         Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req );

    KernelRuntime& kernels_; ///< the DSL kernel runtime the fills launch through
    Dispatcher& dispatcher_; ///< the dispatcher the scratch buffer comes from
    Type::uint32 block_size_; ///< the solver's launch block size
    Type::uint32 seed_ = 0; ///< current seed
    Type::uint32 step_ = 0; ///< current step counter

    /**
     * @brief Scratch for the horizontal convolution pass; element type follows the
     * run's complex ceiling.
     */
    TaggedDeviceBuffer scratch_;
};

// Defined here rather than in the .cu because both engines instantiate it with
// their own white-noise fill, and a template definition in a translation unit is
// invisible to the other.
template <typename WhiteFn>
inline void RngPhilox::generateCorrelated( void* buffer, Type::uint32 count, DSL::VectorType elem,
                                  Type::real real_amp, Type::real imag_amp,
                                  const Compute::Device::NoiseRequest& req, WhiteFn&& white ) {
    const Type::real sx = req.correlation_length / req.dx;
    const Type::real sy = req.correlation_length / req.dy;

    // Sub-pixel correlation: fall back to plain Gaussian (matches the host RNG).
    if ( sx < Type::real( 0.5 ) && sy < Type::real( 0.5 ) ) {
        white( buffer, real_amp, imag_amp );
        return;
    }

    const Type::real csx = std::max( Type::real( 0.5 ), sx );
    const Type::real csy = std::max( Type::real( 0.5 ), sy );
    const Type::real gain = Rng::gaussianKernelGain( csx ) * Rng::gaussianKernelGain( csy );

    // The scratch buffer must match the noise buffer's element type (the DSL
    // convolve kernels resolve at the run ceiling = elem).
    if ( !scratch_.devicePtr() || scratch_.count() != count || scratch_.elem() != elem )
        scratch_.construct( dispatcher_, elem, count, "rng_scratch", BufferPersistence::PersistentDevice );

    // White unit normals -> separable convolution -> rescale to the amplitude.
    white( buffer, Type::real( 1 ), Type::real( 1 ) );
    launchNoiseConvolve( buffer, scratch_.devicePtr(), req, csx, 0, "noise_conv_h" );
    launchNoiseConvolve( scratch_.devicePtr(), buffer, req, csy, 1, "noise_conv_v" );
    launchNoiseScale( buffer, count, real_amp / gain, imag_amp / gain );
}

} // namespace PHOENIX
