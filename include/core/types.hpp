#pragma once

/**
 * @file types.hpp
 * @brief PHOENIX type system and its compiler-portability macros.
 *
 * BACKEND-NEUTRAL and CUDA-FREE: included by nvcc translation units (`.cu`,
 * where `__CUDACC__` is defined) and by host-compiler ones (`.cpp` under
 * cl.exe/g++), and buildable with no CUDA toolkit present at all, because a
 * Vulkan-only build is supported. Scalar types are therefore `std::`, never
 * `thrust::`.
 *
 * There are no `__global__` kernels: all device code is JIT-compiled DSL (see
 * kernels/dsl/). `Type::complex` is a HOST type describing matrix element layout
 * and performing host-side arithmetic (envelopes, normalization, analysis); the
 * device never sees it.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace PHOENIX::Type {

/**
 * @brief Host real scalar. The host side is always fp64 (single source of truth). The
 * DEVICE precision is a runtime choice: each matrix carries its own device
 * element type (DSL::VectorType) and the JIT kernels compile at the run's
 * precision ceiling (`--precision`). Host<->device syncs convert (demote/widen)
 * as needed.
 */
using real = double;

/**
 * @brief Host complex scalar. `std::complex<T>` is guaranteed by the standard to have
 * the layout of `T[2]`, which is what lets DeviceMatrix reinterpret host
 * buffers as device elements when the sizes match.
 */
using complex = std::complex<real>;

using ulong = size_t;        ///< Host unsigned size type.
using uint32 = unsigned int; ///< Host 32-bit unsigned type.

/** @brief Host-side matrix storage. */
template <typename T>
using host_vector = std::vector<T>;

} // namespace PHOENIX::Type

// Portability annotations for code shared between nvcc and the host compiler.
#ifdef __CUDACC__
// nvcc path.
    #define PHOENIX_INLINE __inline__
// Kernel functions are static under nvcc to avoid name mangling.
    #define PHOENIX_COMPILER_SPECIFIC static
    #define PHOENIX_HOST_DEVICE __host__ __device__
    #define PHOENIX_DEVICE __device__
    #define PHOENIX_HOST __host__
    #define PHOENIX_GLOBAL __global__
    #define PHOENIX_RESTRICT __restrict__
    #define PHOENIX_ALIGNED( x )
#else
// Host-compiler path: these annotate device code and must expand to nothing
// (or plain inline) so the host compiler accepts the shared headers.
    #define PHOENIX_INLINE inline
    #define PHOENIX_COMPILER_SPECIFIC inline
    #define PHOENIX_HOST_DEVICE
    #define PHOENIX_DEVICE
    #define PHOENIX_HOST
    #define PHOENIX_GLOBAL
    #ifdef _MSC_VER
        #define PHOENIX_RESTRICT __restrict
    #else
        #define PHOENIX_RESTRICT __restrict__
    #endif
    #define PHOENIX_ALIGNED( x )
#endif

/**
 * @brief Scalar math helpers shared by host code.
 *
 * real/imag/abs2/conjugate/mi_conjugate/arg plus a set of `using std::`
 * re-exports that let call sites write `Math::sqrt(x)` uniformly for real and
 * complex arguments.
 */
namespace PHOENIX::Math {

/** @brief Real part of a complex value. */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real real( const Type::complex& x ) {
    return x.real();
}
/** @brief Imaginary part of a complex value. */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real imag( const Type::complex& x ) {
    return x.imag();
}

/** @brief Real part of a real value (identity), so generic code can call real() uniformly. */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real real( const Type::real& x ) {
    return x;
}
/** @brief Imaginary part of a real value (always zero), so generic code can call imag() uniformly. */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real imag( const Type::real& x ) {
    return Type::real( 0.0 );
}

/** @brief Squared modulus |z|² of a complex value. */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real abs2( const Type::complex& x ) {
    const auto x_real = real( x );
    const auto x_imag = imag( x );
    return x_real * x_real + x_imag * x_imag;
}

/** @brief Squared magnitude of a real value. */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real abs2( const Type::real x ) {
    return x * x;
}

/** @brief Complex conjugate. */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::complex conjugate( const Type::complex z ) {
    return Type::complex( real( z ), -imag( z ) );
}

/** @brief -i·z. */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::complex mi_conjugate( const Type::complex z ) {
    return Type::complex( imag( z ), -real( z ) );
}

/** @brief Argument (phase) of a complex value. */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real arg( const Type::complex z ) {
    return std::arg( z );
}

// Pulling these into this namespace maps them to Math::x, so a call site can
// use one spelling for both real and complex arguments.
using std::abs;
using std::atan2;
using std::cos;
using std::exp;
using std::log;
using std::max;
using std::min;
using std::pow;
using std::sin;
using std::sqrt;
using std::tan;

} // namespace PHOENIX::Math

/**
 * @brief Complex ordering by magnitude — needed so the extrema reductions and
 * std::minmax_element can rank complex values.
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE bool operator<( const PHOENIX::Type::complex& a, const PHOENIX::Type::complex& b ) {
    return PHOENIX::Math::abs2( a ) < PHOENIX::Math::abs2( b );
}
/** @brief Complex ordering by magnitude (greater-than); see operator<. */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE bool operator>( const PHOENIX::Type::complex& a, const PHOENIX::Type::complex& b ) {
    return PHOENIX::Math::abs2( a ) > PHOENIX::Math::abs2( b );
}
