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

#include "compute/device/rng.hpp"
#include "cuda/typedef.cuh"
#include "solver/tagged_device_buffer.hpp"

#include <thrust/device_vector.h>

namespace PHOENIX {

class KernelRuntime;

class RngCUDA final : public Compute::Device::RNG {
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

    Engine      engine() const { return engine_; }
    Type::uint32 seed() const { return seed_; }
    Type::uint32 step() const { return step_; }

   private:
    KernelRuntime& jit_;
    Dispatcher& dispatcher_;
    Engine       engine_;
    Type::uint32 block_size_;
    Type::uint32 seed_ = 0;
    Type::uint32 step_ = 0;

    // cuRAND engine: per-element device state, lazily (re-)initialized on the
    // first generateNoise after construction/reseed.
    thrust::device_vector<curandState> curand_state_;
    bool curand_need_init_ = true;

    // Correlated-noise pipeline: scratch for the horizontal convolution pass.
    // The element type follows the run's complex ceiling (TaggedDeviceBuffer).
    PHOENIX::TaggedDeviceBuffer scratch_;

    // Launch the DSL Philox fill kernel (gaussian or uniform) on the default
    // stream. Per-call values (seed/step/amplitudes) ride the scalar overrides.
    void launchPhiloxFill( void* buffer, Type::uint32 count, Type::real real_amp,
                           Type::real imag_amp, const std::string& prefix, bool gaussian );
    void launchNoiseConvolve( void* in, void* out, const Compute::Device::NoiseRequest& req,
                              Type::real sigma, int axis, const char* prefix );
    void launchNoiseScale( void* buffer, Type::uint32 count, Type::real real_scale, Type::real imag_scale );

    void generatePhilox( void* buffer, Type::uint32 count, DSL::VectorType elem,
                         Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req );
    void generateCurand( void* buffer, Type::uint32 count, DSL::VectorType elem,
                         Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req );

    // One templated cuRAND fill kernel launch, dispatched on `elem` (Complex32
    // vs Complex64): the AOT kernels must write the buffer's actual element
    // size or a complex32 buffer would overflow on complex64 writes.
    void fillCurandFill( DSL::VectorType elem, curandState* state, void* buffer,
                         Type::uint32 count, Type::real real_amp, Type::real imag_amp, bool gaussian );

    // Correlated noise: white field -> separable Gaussian convolution ->
    // rescale to the white-noise amplitude. `white` fills `dst` with unit
    // normals (engine-specific).
    template <typename WhiteFn>
    void generateCorrelated( void* buffer, Type::uint32 count, DSL::VectorType elem,
                             Type::real real_amp, Type::real imag_amp,
                             const Compute::Device::NoiseRequest& req, WhiteFn&& white );
};

} // namespace PHOENIX
