#pragma once

/**
 * @file rng_cuda.hpp
 * @brief CUDA backend of the device RNG abstraction.
 */

#include "backend/rng_philox.hpp"
#include "compute/device/rng.hpp"
#include "core/types.hpp"
#include "solver/tagged_device_buffer.hpp"

#include <curand_kernel.h>
#include <thrust/device_vector.h>

namespace PHOENIX {

class KernelRuntime;

/**
 * @brief CUDA RNG: Philox (DSL) by default, cuRAND as an opt-in native engine.
 * @note Philox is counter-based and stateless with host-visible seed and step counters, so the
 * noise stream is identical on every backend and migratable; its noise kernels are DSL-generated
 * and launched through the JIT runtime. cuRAND state is owned here, not by the matrix container,
 * and noise generation runs outside the recorded execution plan.
 */
class RngCUDA final : public RngPhilox {
   public:
    /**
     * @brief The selectable noise engines.
     */
    enum class Engine {
        Philox, ///< counter-based DSL generator (default, cross-backend reproducible)
        Curand, ///< native cuRAND engine (CUDA only)
    };

    /**
     * @brief Constructs the RNG for @p jit and @p dispatcher using @p engine and @p block_size.
     * @param[in,out] jit [KernelRuntime&] TODO
     * @param[in,out] dispatcher [Dispatcher&] TODO
     * @param[in] engine [Engine] TODO
     * @param[in] block_size [Type::uint32] TODO
     */
    RngCUDA( KernelRuntime& jit, Dispatcher& dispatcher, Engine engine, Type::uint32 block_size );

    /**
     * @brief Resets the stream to @p seed, forcing a cuRAND state reseed on the next fill.
     * @param[in] seed [Type::uint32] TODO
     */
    void reseed( Type::uint32 seed ) override;
    /**
     * @brief Fills @p buffer with white or correlated noise at the requested amplitude.
     * @param[in,out] buffer [void*] TODO
     * @param[in] count [Type::uint32] TODO
     * @param[in] elem [DSL::VectorType] TODO
     * @param[in] real_amp [Type::real] TODO
     * @param[in] imag_amp [Type::real] TODO
     * @param[in] req [const Compute::Device::NoiseRequest&] TODO
     */
    void generateNoise( void* buffer, Type::uint32 count, DSL::VectorType elem,
                        Type::real real_amp, Type::real imag_amp,
                        const Compute::Device::NoiseRequest& req ) override;

    /**
     * @brief The active engine.
     * @return [Engine] TODO
     */
    Engine engine() const { return engine_; }

   private:
    Engine engine_; ///< the active engine

    thrust::device_vector<curandState> curand_state_; ///< per-element state, seeded lazily
    bool curand_need_init_ = true; ///< true when curand_state_ must be reseeded

    /**
     * @brief The cuRAND path of generateNoise.
     * The state array is seeded lazily and whenever the element count changes, then reused across steps
     * so the stream advances instead of restarting.
     * @param[in,out] buffer [void*] TODO
     * @param[in] count [Type::uint32] TODO
     * @param[in] elem [DSL::VectorType] TODO
     * @param[in] real_amp [Type::real] TODO
     * @param[in] imag_amp [Type::real] TODO
     * @param[in] req [const Compute::Device::NoiseRequest&] TODO
     */
    void generateCurand( void* buffer, Type::uint32 count, DSL::VectorType elem,
                         Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req );

    /**
     * @brief Dispatches a cuRAND fill kernel over a device complex field.
     * The kernel must write the buffer's actual element size: a complex32 buffer would overflow if
     * the complex64 kernel wrote it.
     * @param[in] elem [DSL::VectorType] TODO
     * @param[in,out] state [curandState*] TODO
     * @param[in,out] buffer [void*] TODO
     * @param[in] count [Type::uint32] TODO
     * @param[in] real_amp [Type::real] TODO
     * @param[in] imag_amp [Type::real] TODO
     * @param[in] gaussian [bool] TODO
     * @note fp32 runs the same arithmetic in float, so the two paths differ only in the element type.
     */
    void fillCurandFill( DSL::VectorType elem, curandState* state, void* buffer,
                         Type::uint32 count, Type::real real_amp, Type::real imag_amp, bool gaussian );

};

}
