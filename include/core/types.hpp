#pragma once

/**
 * The PHOENIX type system and its compiler-portability macros.
 *
 * This header is BACKEND-NEUTRAL and CUDA-FREE. It is included by nvcc
 * translation units (`.cu`, where `__CUDACC__` is defined) and by host-compiler
 * ones (`.cpp` under cl.exe/g++, where it is not) — and, critically, it must
 * stay buildable with no CUDA toolkit present at all, because a Vulkan-only
 * build is the goal. That is why the scalar types are `std::`, not `thrust::`:
 * thrust ships with CUDA, so a thrust type here would make every consumer
 * require the toolkit.
 *
 * There are no `__global__` kernels anywhere in PHOENIX any more — all device
 * code is JIT-compiled DSL (see kernels/dsl/). `Type::complex` is therefore a
 * HOST type: it describes matrix element layout and does host-side arithmetic
 * (envelopes, normalization, analysis). The device never sees it.
 *
 * Formerly include/cuda/typedef.cuh.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace PHOENIX::Type {

// Real Numbers. The HOST side is always fp64 (single source of truth) — the
// build's -DPRECISION no longer selects a host scalar type. The DEVICE
// precision is a runtime choice: each matrix carries its own device element
// type (DSL::VectorType) and the JIT kernels compile at the run's precision
// ceiling (--precision). Host->device syncs convert (demote/widen) as needed.
using real = double;

// Complex numbers.
//
// std::complex<T> is GUARANTEED by the standard to have the layout of T[2]
// ([complex.numbers]), which is what lets DeviceMatrix reinterpret host buffers
// as device elements when the sizes match. thrust::complex only happened to
// have that layout. This also removes the reason for the
// THRUST_DISABLE_ABI_NAMESPACE build flag, which existed solely to keep this
// type's mangling identical between nvcc and the host compiler.
using complex = std::complex<real>;

using ulong = size_t;
using uint32 = unsigned int;

// Host-side matrix storage.
template <typename T>
using host_vector = std::vector<T>;

} // namespace PHOENIX::Type

#ifdef __CUDACC__
// nvcc path
    #define PHOENIX_INLINE __inline__
// For the GPU Version, the Kernel Functions are static to avoid name mangling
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
 * Scalar math helpers shared by host code.
 *
 * Formerly PHOENIX::CUDA — renamed because nothing in here is CUDA: it is
 * real/imag/abs2/conjugate plus a set of `using std::` re-exports that let call
 * sites write `Math::sqrt(x)` uniformly for real and complex arguments.
 */
namespace PHOENIX::Math {

PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real real( const Type::complex& x ) {
    return x.real();
}
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real imag( const Type::complex& x ) {
    return x.imag();
}

// For real numbers, the operators can be the same
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real real( const Type::real& x ) {
    return x;
}
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real imag( const Type::real& x ) {
    return Type::real( 0.0 );
}

PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real abs2( const Type::complex& x ) {
    const auto x_real = real( x );
    const auto x_imag = imag( x );
    return x_real * x_real + x_imag * x_imag;
}

PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real abs2( const Type::real x ) {
    return x * x;
}

PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::complex conjugate( const Type::complex z ) {
    return Type::complex( real( z ), -imag( z ) );
}

// Calculates -i*z
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::complex mi_conjugate( const Type::complex z ) {
    return Type::complex( imag( z ), -real( z ) );
}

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

// Ordering for complex numbers, by magnitude — needed so the extrema reductions
// and std::minmax_element can rank complex values.
PHOENIX_HOST_DEVICE static PHOENIX_INLINE bool operator<( const PHOENIX::Type::complex& a, const PHOENIX::Type::complex& b ) {
    return PHOENIX::Math::abs2( a ) < PHOENIX::Math::abs2( b );
}
PHOENIX_HOST_DEVICE static PHOENIX_INLINE bool operator>( const PHOENIX::Type::complex& a, const PHOENIX::Type::complex& b ) {
    return PHOENIX::Math::abs2( a ) > PHOENIX::Math::abs2( b );
}
