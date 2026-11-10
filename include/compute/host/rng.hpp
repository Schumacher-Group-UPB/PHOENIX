#pragma once

/**
 * @file rng.hpp
 * @brief Host-side noise primitives.
 *
 * Uses the same Philox core as the device RNG, so a seed reproducibly produces the same field on
 * every platform. Every fill accumulates into the buffer (buf[i] += noise).
 */

#include <cstddef>
#include "core/types.hpp"

namespace PHOENIX::Compute::Host {

/**
 * @brief Host-side noise generator; fills accumulate rather than overwrite.
 */
class RNG {
   public:
    /**
     * @brief Uniform white noise in [-amplitude, +amplitude] on each channel.
     * @param[in,out] buf [Type::complex*] TODO
     * @param[in] N [size_t] TODO
     * @param[in] amplitude [Type::real] TODO
     * @param[in] seed [Type::uint32] TODO
     */
    void fillUniform( Type::complex* buf, size_t N, Type::real amplitude, Type::uint32 seed );
    /**
     * @brief Adds uniform white noise to a real buffer.
     * @param[in,out] buf [Type::real*] TODO
     * @param[in] N [size_t] TODO
     * @param[in] amplitude [Type::real] TODO
     * @param[in] seed [Type::uint32] TODO
     */
    void fillUniform( Type::real* buf, size_t N, Type::real amplitude, Type::uint32 seed );

    /**
     * @brief Gaussian (normal) white noise with std-dev = amplitude.
     * @param[in,out] buf [Type::complex*] TODO
     * @param[in] N [size_t] TODO
     * @param[in] amplitude [Type::real] TODO
     * @param[in] seed [Type::uint32] TODO
     */
    void fillGaussian( Type::complex* buf, size_t N, Type::real amplitude, Type::uint32 seed );
    /**
     * @brief Adds Gaussian white noise to a real buffer.
     * @param[in,out] buf [Type::real*] TODO
     * @param[in] N [size_t] TODO
     * @param[in] amplitude [Type::real] TODO
     * @param[in] seed [Type::uint32] TODO
     */
    void fillGaussian( Type::real* buf, size_t N, Type::real amplitude, Type::uint32 seed );

    /**
     * @brief Spatially correlated Gaussian noise: white noise convolved with a 2-D separable
     * Gaussian of width @p correlation_length, rescaled so its RMS equals @p amplitude.
     * The correlation length is converted to pixel sigmas, each clamped to at least
     * 0.5 px; a length that is sub-pixel in both directions falls back to plain
     * Gaussian noise. The convolved field is then rescaled per channel so its RMS
     * equals `amplitude`.
     * @param[in,out] buf [Type::complex*] TODO
     * @param[in] N_c [size_t] TODO
     * @param[in] N_r [size_t] TODO
     * @param[in] amplitude [Type::real] TODO
     * @param[in] seed [Type::uint32] TODO
     * @param[in] correlation_length [Type::real] TODO
     * @param[in] dx [Type::real] TODO
     * @param[in] dy [Type::real] TODO
     */
    void fillCorrelated( Type::complex* buf, size_t N_c, size_t N_r, Type::real amplitude, Type::uint32 seed,
                         Type::real correlation_length, Type::real dx, Type::real dy );
    /**
     * @brief Real-buffer overload of fillCorrelated; see above.
     * @param[in,out] buf [Type::real*] TODO
     * @param[in] N_c [size_t] TODO
     * @param[in] N_r [size_t] TODO
     * @param[in] amplitude [Type::real] TODO
     * @param[in] seed [Type::uint32] TODO
     * @param[in] correlation_length [Type::real] TODO
     * @param[in] dx [Type::real] TODO
     * @param[in] dy [Type::real] TODO
     */
    void fillCorrelated( Type::real* buf, size_t N_c, size_t N_r, Type::real amplitude, Type::uint32 seed,
                         Type::real correlation_length, Type::real dx, Type::real dy );
};

}
