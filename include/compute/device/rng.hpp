#pragma once

/**
 * @file rng.hpp
 * @brief Device-side RNG primitives.
 *
 * Counter-based Philox is the default, so identical seeds give an identical stream on every
 * backend; a backend may offer a native engine instead, and cross-backend stream equality then
 * only holds when all backends use the same engine. Noise runs outside the recorded execution
 * plan, regenerated once per time step.
 */

#include <cstdint>

#include "core/types.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX::Compute::Device {

/**
 * @brief Distribution of the generated noise field.
 */
enum class NoiseType {
    Random,     ///< uniform white noise.
    Gaussian,   ///< normal white noise.
    Correlated, ///< spatially correlated Gaussian noise.
};

/**
 * @brief Maps the CLI/GUI keyword ("random" | "gauss" | "perlin") to the enum.
 * @param[in] s [const std::string&] Keyword: `"random"`, `"perlin"`, or anything else for Gaussian.
 * @return [NoiseType] `Random` for "random", `Correlated` for "perlin", otherwise `Gaussian`.
 */
inline NoiseType noiseTypeFromString( const std::string& s ) {
    if ( s == "random" ) return NoiseType::Random;
    if ( s == "perlin" ) return NoiseType::Correlated;
    return NoiseType::Gaussian;
}

/**
 * @brief Per-call noise generation parameters.
 * @note Only @p type is needed for Random and Gaussian; Correlated additionally uses the buffer
 * geometry and the physical correlation length and spacing.
 */
struct NoiseRequest {
    NoiseType type = NoiseType::Gaussian; ///< distribution of the generated noise.
    Type::uint32 width  = 0;             ///< buffer width (columns), row-major
    Type::uint32 height = 0;             ///< buffer height (rows)
    Type::real correlation_length = 0;   ///< physical units, for Correlated
    Type::real dx = 1;                   ///< physical spacing along width
    Type::real dy = 1;                   ///< physical spacing along height
};

/**
 * @brief Backend-neutral device noise generator.
 */
class RNG {
   public:
    /**
     * @brief Virtual destructor.
     */
    virtual ~RNG() = default;

    /**
     * @brief Restarts the noise stream from @p seed, applied on the next generateNoise.
     * @param[in] seed [Type::uint32] Philox key for the restarted stream.
     */
    virtual void reseed( Type::uint32 seed ) = 0;

    /**
     * @brief Fills @p buffer with @p count complex noise values and advances the stream counter.
     * @param[in,out] buffer [void*] Device buffer of `count` complex values, accumulated into.
     * @param[in] count [Type::uint32] Number of complex values to generate.
     * @param[in] elem [DSL::VectorType] The device element type, Complex32 or Complex64; exactly
     * DSL::vectorTypeSize(elem) bytes are written per value.
     * @param[in] real_amp [Type::real] Amplitude of the real channel.
     * @param[in] imag_amp [Type::real] Amplitude of the imaginary channel.
     * @param[in] req [const NoiseRequest&] Distribution and, for Correlated, buffer geometry and correlation parameters.
     * @note Each channel gets the distribution scaled by its amplitude. Non-blocking, and runs on
     * the default stream.
     */
    virtual void generateNoise( void* buffer, Type::uint32 count, DSL::VectorType elem,
                                Type::real real_amp, Type::real imag_amp,
                                const NoiseRequest& req ) = 0;

    /**
     * @brief The noise stream position, for resumable and bit-reproducible noise.
     * @return [std::uint64_t] The per-step Philox counter, so a saved project can restore a mid-run stream. An
     * engine that cannot resume mid-stream returns 0 and ignores setDeviceStep, which the caller
     * treats as physical-equivalence only.
     */
    virtual std::uint64_t deviceStep() const { return 0; }
    /**
     * @brief Restores a stream position saved by deviceStep().
     * @param[in] step [std::uint64_t] Stream position previously returned by deviceStep().
     */
    virtual void setDeviceStep( std::uint64_t step ) { ( void )step; }
};

}
