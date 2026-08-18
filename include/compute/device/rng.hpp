#pragma once

// Device-side RNG primitives (PHOENIX::Compute::Device::RNG).
//
// Backend-neutral abstraction over noise generation for the solver's stochastic
// path. Obtained from the Dispatcher (Dispatcher::getRNG), mirroring the device
// FFT pattern. The default engine is counter-based Philox (D-15) so identical
// seeds produce an identical noise stream on every backend; a backend may also
// expose a native engine (e.g. cuRAND) behind the same interface as an opt-in
// performance variant — cross-backend stream equality then only holds when all
// backends use the same engine.
//
// Noise generation runs outside the recorded execution plan: the solver
// regenerates one noise buffer per time step, and the RK kernels consume it
// (args.dev_ptrs.random_number). Reseeding resets the engine's stream; the
// engine state is host-visible where possible (Philox counters) so it can be
// migrated by subplan 08.

#include "cuda/typedef.cuh"

namespace PHOENIX::Compute::Device {

class RNG {
   public:
    virtual ~RNG() = default;

    // Restart the noise stream from `seed`. Applies on the next
    // generateNoise call.
    virtual void reseed( Type::uint32 seed ) = 0;

    // Fill `buffer` with `count` complex noise values
    // (real ~ N(0,1)*real_amp, imag ~ N(0,1)*imag_amp) and advance the
    // per-step stream counter. Non-blocking; runs on the default stream.
    virtual void generateNoise( Type::complex* buffer, Type::uint32 count,
                                Type::real real_amp, Type::real imag_amp ) = 0;
};

} // namespace PHOENIX::Compute::Device
