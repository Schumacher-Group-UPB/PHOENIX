#pragma once

// CUDA backend of the device RNG abstraction (Compute::Device::RNG).
//
// Two engines behind the same interface:
//   - Philox (default, D-15): counter-based, stateless, host-visible seed/step
//     counters -> identical noise stream on every backend, migratable (subplan 08).
//   - Curand: the former solver RNG (curandState + curand_normal2), kept as a
//     native-CUDA opt-in engine that reproduces the legacy noise stream exactly.
//
// Engine state (the curandState buffer) is owned here, not by the matrix
// container. Noise generation runs outside the recorded execution plan.

#include "compute/device/rng.hpp"
#include "cuda/typedef.cuh"

#include <thrust/device_vector.h>

namespace PHOENIX {

class RngCUDA final : public Compute::Device::RNG {
   public:
    enum class Engine { Philox, Curand };

    // `block_size` is the solver's launch block size (system.block_size).
    RngCUDA( Engine engine, Type::uint32 block_size );

    void reseed( Type::uint32 seed ) override;
    void generateNoise( Type::complex* buffer, Type::uint32 count,
                        Type::real real_amp, Type::real imag_amp,
                        const Compute::Device::NoiseRequest& req ) override;

    Engine      engine() const { return engine_; }
    Type::uint32 seed() const { return seed_; }
    Type::uint32 step() const { return step_; }

   private:
    Engine       engine_;
    Type::uint32 block_size_;
    Type::uint32 seed_ = 0;
    Type::uint32 step_ = 0;

    // cuRAND engine: per-element device state, lazily (re-)initialized on the
    // first generateNoise after construction/reseed.
    thrust::device_vector<curandState> curand_state_;
    bool curand_need_init_ = true;

    // Correlated-noise pipeline: scratch for the horizontal convolution pass.
    thrust::device_vector<Type::complex> scratch_;

    void generatePhilox( Type::complex* buffer, Type::uint32 count, Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req );
    void generateCurand( Type::complex* buffer, Type::uint32 count, Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req );

    // Correlated noise: white field -> separable Gaussian convolution ->
    // rescale to the white-noise amplitude. `white` fills `dst` with unit
    // normals (engine-specific).
    template <typename WhiteFn>
    void generateCorrelated( Type::complex* buffer, Type::uint32 count, Type::real real_amp, Type::real imag_amp,
                             const Compute::Device::NoiseRequest& req, WhiteFn&& white );
};

} // namespace PHOENIX
