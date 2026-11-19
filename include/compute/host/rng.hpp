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
     * @param[in,out] buf [Type::complex*] Buffer the noise is added to in place (`buf[i] += noise`); `N` elements (`N_c * N_r` for correlated fills).
     * @param[in] N [size_t] Number of elements in `buf`.
     * @param[in] amplitude [Type::real] Noise amplitude: half-width for uniform noise, standard deviation for Gaussian, target RMS for correlated noise.
     * @param[in] seed [Type::uint32] Philox key; the same seed and size reproduce the same field.
     */
    void fillUniform( Type::complex* buf, size_t N, Type::real amplitude, Type::uint32 seed );
    /**
     * @brief Adds uniform white noise to a real buffer.
     * @param[in,out] buf [Type::real*] Buffer the noise is added to in place (`buf[i] += noise`); `N` elements (`N_c * N_r` for correlated fills).
     * @param[in] N [size_t] Number of elements in `buf`.
     * @param[in] amplitude [Type::real] Noise amplitude: half-width for uniform noise, standard deviation for Gaussian, target RMS for correlated noise.
     * @param[in] seed [Type::uint32] Philox key; the same seed and size reproduce the same field.
     */
    void fillUniform( Type::real* buf, size_t N, Type::real amplitude, Type::uint32 seed );

    /**
     * @brief Gaussian (normal) white noise with std-dev = amplitude.
     * @param[in,out] buf [Type::complex*] Buffer the noise is added to in place (`buf[i] += noise`); `N` elements (`N_c * N_r` for correlated fills).
     * @param[in] N [size_t] Number of elements in `buf`.
     * @param[in] amplitude [Type::real] Noise amplitude: half-width for uniform noise, standard deviation for Gaussian, target RMS for correlated noise.
     * @param[in] seed [Type::uint32] Philox key; the same seed and size reproduce the same field.
     */
    void fillGaussian( Type::complex* buf, size_t N, Type::real amplitude, Type::uint32 seed );
    /**
     * @brief Adds Gaussian white noise to a real buffer.
     * @param[in,out] buf [Type::real*] Buffer the noise is added to in place (`buf[i] += noise`); `N` elements (`N_c * N_r` for correlated fills).
     * @param[in] N [size_t] Number of elements in `buf`.
     * @param[in] amplitude [Type::real] Noise amplitude: half-width for uniform noise, standard deviation for Gaussian, target RMS for correlated noise.
     * @param[in] seed [Type::uint32] Philox key; the same seed and size reproduce the same field.
     */
    void fillGaussian( Type::real* buf, size_t N, Type::real amplitude, Type::uint32 seed );

    /**
     * @brief Spatially correlated Gaussian noise: white noise convolved with a 2-D separable
     * Gaussian of width @p correlation_length, rescaled so its RMS equals @p amplitude.
     * The correlation length is converted to pixel sigmas, each clamped to at least
     * 0.5 px; a length that is sub-pixel in both directions falls back to plain
     * Gaussian noise. The convolved field is then rescaled per channel so its RMS
     * equals `amplitude`.
     * @param[in,out] buf [Type::complex*] Buffer the noise is added to in place (`buf[i] += noise`); `N` elements (`N_c * N_r` for correlated fills).
     * @param[in] N_c [size_t] Number of columns (fast dimension) of the row-major grid.
     * @param[in] N_r [size_t] Number of rows of the row-major grid.
     * @param[in] amplitude [Type::real] Noise amplitude: half-width for uniform noise, standard deviation for Gaussian, target RMS for correlated noise.
     * @param[in] seed [Type::uint32] Philox key; the same seed and size reproduce the same field.
     * @param[in] correlation_length [Type::real] Correlation length in the same physical units as `dx` and `dy`.
     * @param[in] dx [Type::real] Grid spacing along x.
     * @param[in] dy [Type::real] Grid spacing along y.
     */
    void fillCorrelated( Type::complex* buf, size_t N_c, size_t N_r, Type::real amplitude, Type::uint32 seed,
                         Type::real correlation_length, Type::real dx, Type::real dy );
    /**
     * @brief Real-buffer overload of fillCorrelated; see above.
     * @param[in,out] buf [Type::real*] Buffer the noise is added to in place (`buf[i] += noise`); `N` elements (`N_c * N_r` for correlated fills).
     * @param[in] N_c [size_t] Number of columns (fast dimension) of the row-major grid.
     * @param[in] N_r [size_t] Number of rows of the row-major grid.
     * @param[in] amplitude [Type::real] Noise amplitude: half-width for uniform noise, standard deviation for Gaussian, target RMS for correlated noise.
     * @param[in] seed [Type::uint32] Philox key; the same seed and size reproduce the same field.
     * @param[in] correlation_length [Type::real] Correlation length in the same physical units as `dx` and `dy`.
     * @param[in] dx [Type::real] Grid spacing along x.
     * @param[in] dy [Type::real] Grid spacing along y.
     */
    void fillCorrelated( Type::real* buf, size_t N_c, size_t N_r, Type::real amplitude, Type::uint32 seed,
                         Type::real correlation_length, Type::real dx, Type::real dy );
};

}
