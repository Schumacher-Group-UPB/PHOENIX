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
     * @param[in,out] jit [KernelRuntime&] Kernel runtime the DSL fills are launched through.
     * @param[in,out] dispatcher [Dispatcher&] Dispatcher that supplies the scratch buffer.
     * @param[in] engine [Engine] Noise engine, Philox or cuRAND.
     * @param[in] block_size [Type::uint32] Threads per block for every fill launch.
     */
    RngCUDA( KernelRuntime& jit, Dispatcher& dispatcher, Engine engine, Type::uint32 block_size );

    /**
     * @brief Resets the stream to @p seed, forcing a cuRAND state reseed on the next fill.
     * @param[in] seed [Type::uint32] Seed for the restarted stream.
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
     * @brief The active engine.
     * @return [Engine] Engine selected at construction.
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
     * @param[in,out] buffer [void*] Device address of the field to fill.
     * @param[in] count [Type::uint32] Number of elements to fill.
     * @param[in] elem [DSL::VectorType] Element type of the field.
     * @param[in] real_amp [Type::real] Real-part amplitude.
     * @param[in] imag_amp [Type::real] Imaginary-part amplitude.
     * @param[in] req [const Compute::Device::NoiseRequest&] Noise type, grid dimensions, correlation length and spacing.
     */
    void generateCurand( void* buffer, Type::uint32 count, DSL::VectorType elem,
                         Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req );

    /**
     * @brief Dispatches a cuRAND fill kernel over a device complex field.
     * The kernel must write the buffer's actual element size: a complex32 buffer would overflow if
     * the complex64 kernel wrote it.
     * @param[in] elem [DSL::VectorType] Element type of the field.
     * @param[in,out] state [curandState*] Device array of cuRAND states, one per element.
     * @param[in,out] buffer [void*] Device address of the complex field to fill.
     * @param[in] count [Type::uint32] Number of elements to fill.
     * @param[in] real_amp [Type::real] Real-part amplitude.
     * @param[in] imag_amp [Type::real] Imaginary-part amplitude.
     * @param[in] gaussian [bool] true for unit normals, false for uniform values.
     * @note fp32 runs the same arithmetic in float, so the two paths differ only in the element type.
     */
    void fillCurandFill( DSL::VectorType elem, curandState* state, void* buffer,
                         Type::uint32 count, Type::real real_amp, Type::real imag_amp, bool gaussian );

};

}
