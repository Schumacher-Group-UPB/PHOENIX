#pragma once

/**
 * Philox4x32 counter-based PRNG core (D-15).
 *
 * Pure host+device math (uint32 arithmetic + Box-Muller), written so every
 * backend (CUDA now, Vulkan later) produces the identical noise stream for an
 * identical (key, counter) pair. No vendor RNG library is involved here — that
 * is the point of the counter-based design.
 *
 * The device noise-generation kernel lives in the CUDA backend
 * (source/backend/cuda/rng_cuda.cu); the host-side fill helpers in
 * Compute::Host::RNG (source/compute/host/rng.cpp). Both reuse this core so the
 * stochastic solver noise and the GUI/initial-state noise come from the same
 * Philox stream.
 */

#include "cuda/typedef.cuh"

namespace PHOENIX::Rng {

// Philox4x32-10 constants (Salmon et al., "Parallel Random Numbers: As Easy as
// 1, 2, 3", 2011 — the reference implementation of record is Random123).
constexpr Type::uint32 PHILOX_W0 = 0x9E3779B9u;
constexpr Type::uint32 PHILOX_W1 = 0xBB67AE85u;
constexpr Type::uint32 PHILOX_M0 = 0xD2511F53u;
constexpr Type::uint32 PHILOX_M1 = 0xCD9E8D57u;

struct PhiloxCounter {
    Type::uint32 c0, c1, c2, c3;
};

struct PhiloxKey {
    Type::uint32 k0, k1;
};

// 64-bit multiply-high: returns the low 32 bits, writes the high 32 bits.
PHOENIX_HOST_DEVICE PHOENIX_INLINE Type::uint32 philox_mulhilo( Type::uint32 a, Type::uint32 b, Type::uint32* hi ) {
    const unsigned long long result = (unsigned long long)a * (unsigned long long)b;
    *hi = (Type::uint32)( result >> 32 );
    return (Type::uint32)result;
}

// 10-round Philox4x32 permutation (Random123 reference layout: the high word of
// each 64-bit product is XORed into the *other* pair, no separate swap step).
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

// ------------------------------------------------------------------------ //
// ---- Uniform / normal conversion helpers (shared, host + device) ------- //
// ------------------------------------------------------------------------ //

// Map a uint32 word to a uniform in (0, 1] with 24 bits of mantissa. The same
// mapping runs in every backend and every precision, so the stream is
// reproducible everywhere.
PHOENIX_HOST_DEVICE PHOENIX_INLINE Type::real uniform_unit( Type::uint32 word ) {
    return Type::real( ( word >> 8 ) + Type::uint32( 1 ) ) / Type::real( 16777216.0 );
}

// Map a uint32 word to a uniform in (-1, 1).
PHOENIX_HOST_DEVICE PHOENIX_INLINE Type::real uniform_signed( Type::uint32 word ) {
    return Type::real( 2.0 ) * uniform_unit( word ) - Type::real( 1.0 );
}

// Box-Muller: two independent standard normals from two uniforms in (0, 1].
// Uses std:: math on Type::real (the CUDA::sqrt real overload in typedef.cuh is
// the precedent); thrust's log/cos/sin overloads do not match a plain real
// type under nvcc.
PHOENIX_HOST_DEVICE PHOENIX_INLINE void gaussian_pair( Type::real u1, Type::real u2, Type::real& z0, Type::real& z1 ) {
    const Type::real r = std::sqrt( Type::real( -2.0 ) * std::log( u1 ) );
    const Type::real t = Type::real( 6.283185307179586476925286766559 ) * u2;
    z0                 = r * std::cos( t );
    z1                 = r * std::sin( t );
}

// ------------------------------------------------------------------------ //
// ---- Separable Gaussian correlation kernel (shared) -------------------- //
// ------------------------------------------------------------------------ //

// Radius (pixels) of the 1-D Gaussian kernel used by the correlated-noise
// convolution: max(1, ceil(3*sigma)).
PHOENIX_HOST_DEVICE PHOENIX_INLINE int gaussianKernelRadius( Type::real sigma ) {
    return std::max( 1, (int)std::ceil( Type::real( 3.0 ) * sigma ) );
}

// Unnormalized 1-D Gaussian kernel weight at offset k (standard deviation
// sigma in pixels). Identical formula in the host RNG, the device convolution
// kernels, and the analytic gain so every correlated-noise path matches.
PHOENIX_HOST_DEVICE PHOENIX_INLINE Type::real gaussianKernelWeight( Type::real sigma, int k ) {
    return std::exp( Type::real( -0.5 ) * ( Type::real )k * ( Type::real )k / ( sigma * sigma ) );
}

// Analytic RMS gain of the normalized separable kernel: after convolving a
// unit-variance white field, the field RMS is multiplied by this factor
// (per channel). Used to rescale correlated noise back to the white-noise
// amplitude without a per-realization reduction.
PHOENIX_HOST_DEVICE PHOENIX_INLINE Type::real gaussianKernelGain( Type::real sigma ) {
    const int       r     = gaussianKernelRadius( sigma );
    Type::real      sum   = 0;
    Type::real      sumsq = 0;
    for ( int k = -r; k <= r; ++k ) {
        const Type::real w = gaussianKernelWeight( sigma, k );
        sum += w;
        sumsq += w * w;
    }
    return std::sqrt( sumsq ) / sum; // sqrt(sum (w/sum)^2)
}

} // namespace PHOENIX::Rng
