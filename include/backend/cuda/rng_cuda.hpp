#pragma once

/**
 * @file rng_cuda.hpp
 * @brief CUDA backend of the device RNG abstraction (Compute::Device::RNG).
 *
 * Two engines behind the same interface:
 *   - Philox (default): counter-based, stateless, host-visible seed/step
 *     counters -> identical noise stream on every backend, migratable.
 *     The noise kernels are DSL-generated (rng_gaussian / rng_uniform /
 *     noise_convolve / noise_scale) and launched through the JIT runtime.
 *   - Curand: a native-CUDA opt-in engine (curandState + curand_normal2) whose
 *     kernels are plain CUDA. A backend may offer its own native engine; Philox
 *     is the reproducible default.
 *
 * Engine state (the curandState buffer) is owned here, not by the matrix
 * container. Noise generation runs outside the recorded execution plan.
 */

#include "backend/rng_philox.hpp"
#include "compute/device/rng.hpp"
#include "core/types.hpp"
#include "solver/tagged_device_buffer.hpp"

#include <curand_kernel.h> // curandState
#include <thrust/device_vector.h>

namespace PHOENIX {

class KernelRuntime;

/**
 * @brief CUDA RNG: Philox (DSL) by default, cuRAND as an opt-in native engine.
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
     * @brief Construct the CUDA RNG.
     * @param jit         the solver's DSL kernel runtime (Philox path).
     * @param dispatcher  backs the scratch buffer allocation.
     * @param engine      which engine to use (Philox default, curand opt-in).
     * @param block_size  the solver's launch block size (system.block_size).
     */
    RngCUDA( KernelRuntime& jit, Dispatcher& dispatcher, Engine engine, Type::uint32 block_size );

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
     * @brief The active engine.
     */
    Engine engine() const { return engine_; }

   private:
    Engine engine_; ///< the active engine

    /**
     * @brief cuRAND engine: per-element device state, lazily (re-)initialized on the
     * first generateNoise after construction/reseed.
     */
    thrust::device_vector<curandState> curand_state_;
    bool curand_need_init_ = true; ///< true when curand_state_ must be reseeded

    /**
     * @brief The cuRAND path of generateNoise.
     */
    void generateCurand( void* buffer, Type::uint32 count, DSL::VectorType elem,
                         Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req );

    /**
     * @brief One templated cuRAND fill kernel launch, dispatched on `elem` (Complex32
     * vs Complex64): the kernels must write the buffer's actual element size or
     * a complex32 buffer would overflow on complex64 writes.
     */
    void fillCurandFill( DSL::VectorType elem, curandState* state, void* buffer,
                         Type::uint32 count, Type::real real_amp, Type::real imag_amp, bool gaussian );

};

} // namespace PHOENIX
