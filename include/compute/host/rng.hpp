#pragma once

/**
 * @file rng.hpp
 * @brief Host-side RNG noise primitives (PHOENIX::Compute::Host::RNG).
 *
 * The single generator behind the GUI envelope noise (uniform/gaussian/
 * correlated overlays) and the random initial-state init. It uses the same
 * Philox core as the device RNG (include/kernel/philox.hpp), so "noise" means
 * the same generator everywhere and a seed reproducibly produces the same field
 * on every platform.
 *
 * One-shot fills keyed by an explicit seed. All fills ACCUMULATE into buf
 * (buf[i] += noise).
 */

#include <cstddef>
#include "core/types.hpp"

namespace PHOENIX::Compute::Host {

/** @brief Host-side noise generator; see the file comment for the stream contract. */
class RNG {
   public:
    /** @brief Uniform white noise in [-amplitude, +amplitude] on each channel. */
    void fillUniform( Type::complex* buf, size_t N, Type::real amplitude, Type::uint32 seed );
    /** @brief Real-buffer overload of fillUniform; see above. */
    void fillUniform( Type::real* buf, size_t N, Type::real amplitude, Type::uint32 seed );

    /** @brief Gaussian (normal) white noise with std-dev = amplitude. */
    void fillGaussian( Type::complex* buf, size_t N, Type::real amplitude, Type::uint32 seed );
    /** @brief Real-buffer overload of fillGaussian; see above. */
    void fillGaussian( Type::real* buf, size_t N, Type::real amplitude, Type::uint32 seed );

    /**
     * @brief Spatially correlated Gaussian noise: white noise convolved with a 2-D
     * separable Gaussian of width correlation_length (same units as dx/dy),
     * rescaled so its RMS equals amplitude.
     */
    void fillCorrelated( Type::complex* buf, size_t N_c, size_t N_r, Type::real amplitude, Type::uint32 seed,
                         Type::real correlation_length, Type::real dx, Type::real dy );
    /** @brief Real-buffer overload of fillCorrelated; see above. */
    void fillCorrelated( Type::real* buf, size_t N_c, size_t N_r, Type::real amplitude, Type::uint32 seed,
                         Type::real correlation_length, Type::real dx, Type::real dy );
};

} // namespace PHOENIX::Compute::Host
