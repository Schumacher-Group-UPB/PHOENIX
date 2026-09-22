#pragma once

/**
 * @file rng.hpp
 * @brief Device-side RNG primitives (PHOENIX::Compute::Device::RNG).
 *
 * Backend-neutral abstraction over noise generation for the solver's stochastic
 * path. Obtained from the Dispatcher (Dispatcher::getRNG), mirroring the device
 * FFT pattern. The default engine is counter-based Philox so identical seeds
 * produce an identical noise stream on every backend; a backend may also expose
 * a native engine (e.g. cuRAND) behind the same interface as an opt-in
 * performance variant — cross-backend stream equality then only holds when all
 * backends use the same engine.
 *
 * Noise generation runs outside the recorded execution plan: the solver
 * regenerates one noise buffer per time step, and the RK kernels consume it
 * (args.dev_ptrs.random_number). Reseeding resets the engine's stream; the
 * engine state is host-visible where possible (Philox counters) so it can be
 * migrated between backends.
 */

#include <cstdint>

#include "core/types.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX::Compute::Device {

/** @brief Distribution of the generated noise field. */
enum class NoiseType {
    Random,     ///< uniform white noise.
    Gaussian,   ///< normal white noise.
    Correlated, ///< spatially correlated Gaussian noise.
};

/** @brief Maps the CLI/GUI keyword ("random" | "gauss" | "perlin") to the enum. */
inline NoiseType noiseTypeFromString( const std::string& s ) {
    if ( s == "random" ) return NoiseType::Random;
    if ( s == "perlin" ) return NoiseType::Correlated;
    return NoiseType::Gaussian;
}

/**
 * @brief Per-call noise generation parameters. Only `type` is needed for Random and
 * Gaussian; Correlated additionally uses the buffer geometry (width/height,
 * row-major) and the physical correlation length / spacing.
 */
struct NoiseRequest {
    NoiseType type = NoiseType::Gaussian; ///< distribution of the generated noise.
    Type::uint32 width  = 0;             ///< buffer width  (columns), row-major
    Type::uint32 height = 0;             ///< buffer height (rows)
    Type::real correlation_length = 0;   ///< physical units, for Correlated
    Type::real dx = 1;                   ///< physical spacing along width
    Type::real dy = 1;                   ///< physical spacing along height
};

/** @brief Backend-neutral device noise generator. */
class RNG {
   public:
    /** @brief Virtual destructor. */
    virtual ~RNG() = default;

    /**
     * @brief Restart the noise stream from `seed`. Applies on the next
     * generateNoise call.
     */
    virtual void reseed( Type::uint32 seed ) = 0;

    /**
     * @brief Fill `buffer` with `count` complex noise values according to `req` (each
     * channel ~ distribution × its amplitude) and advance the per-step stream
     * counter. `elem` is the DEVICE element type of the buffer (Complex32 or
     * Complex64 — the host side is always fp64); the engine writes exactly
     * DSL::vectorTypeSize(elem) bytes per value. Non-blocking; runs on the
     * default stream.
     */
    virtual void generateNoise( void* buffer, Type::uint32 count, DSL::VectorType elem,
                                Type::real real_amp, Type::real imag_amp,
                                const NoiseRequest& req ) = 0;

    /**
     * @brief The noise stream position, for resumable / bit-reproducible noise. The
     * counter-based Philox engine exposes its per-step counter, so a saved
     * project can restore the mid-run stream exactly. An engine that cannot be
     * resumed mid-stream (e.g. cuRAND's device-side state) returns 0 / ignores
     * the set; the caller treats that resume as physical-equivalence only.
     */
    virtual std::uint64_t deviceStep() const { return 0; }
    virtual void setDeviceStep( std::uint64_t step ) { ( void )step; }
};

} // namespace PHOENIX::Compute::Device
