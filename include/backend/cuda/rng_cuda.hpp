#pragma once

// CUDA backend of the device RNG abstraction (Compute::Device::RNG).
//
// Two engines behind the same interface:
//   - Philox (default): counter-based, stateless, host-visible seed/step
//     counters -> identical noise stream on every backend, migratable.
//     The noise kernels are DSL-generated (rng_gaussian / rng_uniform /
//     noise_convolve / noise_scale) and launched through the JIT runtime.
//   - Curand: the former solver RNG (curandState + curand_normal2), kept as a
//     native-CUDA opt-in engine that reproduces the legacy noise stream exactly.
//     Its kernels are plain CUDA and stay AOT (a backend may offer its own
//     native engine; Philox is the reproducible default).
//
// Engine state (the curandState buffer) is owned here, not by the matrix
// container. Noise generation runs outside the recorded execution plan.

#include "backend/rng_philox.hpp"
#include "compute/device/rng.hpp"
#include "core/types.hpp"
#include "solver/tagged_device_buffer.hpp"

#include <curand_kernel.h> // curandState (was reaching this via the old cuda/typedef.cuh)
#include <thrust/device_vector.h>

namespace PHOENIX {

class KernelRuntime;

class RngCUDA final : public RngPhilox {
   public:
    enum class Engine { Philox, Curand };

    // `jit` is the solver's DSL kernel runtime (Philox path); `dispatcher` backs
    // the scratch buffer allocation; `block_size` is the solver's launch block
    // size (system.block_size).
    RngCUDA( KernelRuntime& jit, Dispatcher& dispatcher, Engine engine, Type::uint32 block_size );

    void reseed( Type::uint32 seed ) override;
    void generateNoise( void* buffer, Type::uint32 count, DSL::VectorType elem,
                        Type::real real_amp, Type::real imag_amp,
                        const Compute::Device::NoiseRequest& req ) override;

    Engine engine() const { return engine_; }

   private:
    Engine engine_;

    // cuRAND engine: per-element device state, lazily (re-)initialized on the
    // first generateNoise after construction/reseed.
    thrust::device_vector<curandState> curand_state_;
    bool curand_need_init_ = true;


    void generateCurand( void* buffer, Type::uint32 count, DSL::VectorType elem,
                         Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req );

    // One templated cuRAND fill kernel launch, dispatched on `elem` (Complex32
    // vs Complex64): the AOT kernels must write the buffer's actual element
    // size or a complex32 buffer would overflow on complex64 writes.
    void fillCurandFill( DSL::VectorType elem, curandState* state, void* buffer,
                         Type::uint32 count, Type::real real_amp, Type::real imag_amp, bool gaussian );

};

} // namespace PHOENIX
