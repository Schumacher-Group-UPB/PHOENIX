#pragma once

/**
 * @file philox.hpp
 * @brief Philox4x32 counter-based PRNG core shared by the solver and host noise paths.
 *
 * Pure host+device math, so every backend produces the identical stream for an identical
 * (key, counter) pair. No vendor RNG library is involved.
 */

#include "core/types.hpp"

namespace PHOENIX::Rng {

constexpr Type::uint32 PHILOX_W0 = 0x9E3779B9u; ///< Weyl key increment 0. @note Salmon et al., "Parallel Random Numbers: As Easy as 1, 2, 3", 2011; the reference implementation of record is Random123.
constexpr Type::uint32 PHILOX_W1 = 0xBB67AE85u; ///< Weyl key increment 1.
constexpr Type::uint32 PHILOX_M0 = 0xD2511F53u; ///< multiply constant 0.
constexpr Type::uint32 PHILOX_M1 = 0xCD9E8D57u; ///< multiply constant 1.

/**
 * @brief Philox counter (four 32-bit words).
 */
struct PhiloxCounter {
    Type::uint32 c0, c1, c2, c3; ///< counter words.
};

/**
 * @brief Philox key (two 32-bit words).
 */
struct PhiloxKey {
    Type::uint32 k0, k1; ///< key words.
};

/**
 * @brief 64-bit multiply-high: returns the low 32 bits, writes the high 32 bits.
 * @param[in] a [Type::uint32] First factor.
 * @param[in] b [Type::uint32] Second factor.
 * @param[in,out] hi [Type::uint32*] Receives the high 32 bits of `a * b`.
 * @return [Type::uint32] Low 32 bits of `a * b`.
 */
PHOENIX_HOST_DEVICE PHOENIX_INLINE Type::uint32 philox_mulhilo( Type::uint32 a, Type::uint32 b, Type::uint32* hi ) {
    const unsigned long long result = (unsigned long long)a * (unsigned long long)b;
    *hi = (Type::uint32)( result >> 32 );
    return (Type::uint32)result;
}

/**
 * @brief 10-round Philox4x32 permutation.
 * @param[in] ctr [PhiloxCounter] Counter block to permute.
 * @param[in] key [PhiloxKey] Key; its words are advanced by the Weyl increments each round on a local copy.
 * @return [PhiloxCounter] Permuted counter, i.e. four 32-bit random words.
 * @note Random123 reference layout: the high word of each 64-bit product is XORed into the
 * other pair, with no separate swap step.
 */
PHOENIX_HOST_DEVICE PHOENIX_INLINE PhiloxCounter philox4x32_10( PhiloxCounter ctr, PhiloxKey key ) {
    for ( int r = 0; r < 10; ++r ) {
        Type::uint32 hi0, hi1;
        const Type::uint32 lo0 = philox_mulhilo( PHILOX_M0, ctr.c0, &hi0 );
        const Type::uint32 lo1 = philox_mulhilo( PHILOX_M1, ctr.c2, &hi1 );
        ctr = PhiloxCounter{ hi1 ^ ctr.c1 ^ key.k0, lo1, hi0 ^ ctr.c3 ^ key.k1, lo0 };
        key.k0 += PHILOX_W0;
        key.k1 += PHILOX_W1;
    }
    return ctr;
}

/**
 * @brief Maps a uint32 word to a uniform in (0, 1] with 24 bits of mantissa.
 * @param[in] word [Type::uint32] Random 32-bit word; its top 24 bits are used.
 * @return [Type::real] Uniform value in `(0, 1]`.
 * @note The same mapping runs in every backend and precision, so the stream is reproducible.
 */
PHOENIX_HOST_DEVICE PHOENIX_INLINE Type::real uniform_unit( Type::uint32 word ) {
    return Type::real( ( word >> 8 ) + Type::uint32( 1 ) ) / Type::real( 16777216.0 );
}

/**
 * @brief Map a uint32 word to a uniform in (-1, 1].
 * @param[in] word [Type::uint32] Random 32-bit word.
 * @return [Type::real] Uniform value in `(-1, 1]`.
 */
PHOENIX_HOST_DEVICE PHOENIX_INLINE Type::real uniform_signed( Type::uint32 word ) {
    return Type::real( 2.0 ) * uniform_unit( word ) - Type::real( 1.0 );
}

/**
 * @brief Box-Muller: two independent standard normals from two uniforms in (0, 1].
 * @param[in] u1 [Type::real] Uniform in `(0, 1]`; must be non-zero for the logarithm.
 * @param[in] u2 [Type::real] Uniform in `(0, 1]`, the angle fraction.
 * @param[in,out] z0 [Type::real&] Receives the first standard normal.
 * @param[in,out] z1 [Type::real&] Receives the second standard normal.
 */
PHOENIX_HOST_DEVICE PHOENIX_INLINE void gaussian_pair( Type::real u1, Type::real u2, Type::real& z0, Type::real& z1 ) {
    const Type::real r = std::sqrt( Type::real( -2.0 ) * std::log( u1 ) );
    const Type::real t = Type::real( 6.283185307179586476925286766559 ) * u2;
    z0                 = r * std::cos( t );
    z1                 = r * std::sin( t );
}

/**
 * @brief Radius in pixels of the 1-D Gaussian kernel: max(1, ceil(3*sigma)).
 * @param[in] sigma [Type::real] Gaussian width in pixels.
 * @return [int] Kernel half-width in pixels, at least 1.
 */
PHOENIX_HOST_DEVICE PHOENIX_INLINE int gaussianKernelRadius( Type::real sigma ) {
    return std::max( 1, (int)std::ceil( Type::real( 3.0 ) * sigma ) );
}

/**
 * @brief Unnormalized 1-D Gaussian kernel weight at offset @p k, with @p sigma in pixels.
 * @param[in] sigma [Type::real] Gaussian width in pixels.
 * @param[in] k [int] Integer pixel offset from the kernel centre.
 * @return [Type::real] `exp(-k^2 / (2 sigma^2))`.
 * @note The host RNG, the device convolution kernels and the analytic gain share this formula,
 * so every correlated-noise path matches.
 */
PHOENIX_HOST_DEVICE PHOENIX_INLINE Type::real gaussianKernelWeight( Type::real sigma, int k ) {
    return std::exp( Type::real( -0.5 ) * ( Type::real )k * ( Type::real )k / ( sigma * sigma ) );
}

/**
 * @brief Analytic RMS gain of the normalized separable kernel, per channel.
 * @param[in] sigma [Type::real] Gaussian width in pixels.
 * @return [Type::real] RMS gain factor, `sqrt(sum w^2) / sum w` over the kernel.
 * @note Convolving a unit-variance white field multiplies its RMS by this factor, which is how
 * correlated noise is scaled back without a per-realization reduction.
 */
PHOENIX_HOST_DEVICE PHOENIX_INLINE Type::real gaussianKernelGain( Type::real sigma ) {
    const int       r     = gaussianKernelRadius( sigma );
    Type::real      sum   = 0;
    Type::real      sumsq = 0;
    for ( int k = -r; k <= r; ++k ) {
        const Type::real w = gaussianKernelWeight( sigma, k );
        sum += w;
        sumsq += w * w;
    }
    return std::sqrt( sumsq ) / sum;
}

}
