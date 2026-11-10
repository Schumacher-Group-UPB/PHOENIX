#pragma once

/**
 * @file types.hpp
 * @brief PHOENIX scalar types and the nvcc/host portability macros.
 *
 * Backend-neutral and CUDA-free, so a Vulkan-only build needs no CUDA toolkit. The device only
 * sees JIT-compiled DSL; Type::complex is a host type for matrix layout and host arithmetic.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace PHOENIX::Type {

/**
 * @brief Host real scalar, always fp64: the host side is the single source of truth.
 * @note Device precision is a runtime choice: each matrix carries its own DSL::VectorType and
 * the kernels compile at the run's `--precision` ceiling, converting on each sync.
 */
using real = double;

/**
 * @brief Host complex scalar.
 * @note `std::complex<T>` is guaranteed to lay out as `T[2]`, which is what lets DeviceMatrix
 * reinterpret host buffers as device elements when the sizes match.
 */
using complex = std::complex<real>;

/**
 * @brief TODO
 */
using ulong = size_t;        ///< Host unsigned size type.
/**
 * @brief TODO
 */
using uint32 = unsigned int; ///< Host 32-bit unsigned type.

/**
 * @brief Host-side matrix storage.
 * @tparam T TODO
 */
template <typename T>
using host_vector = std::vector<T>;

}

/**
 * @brief Portability annotations for code shared between nvcc and the host compiler.
 * @note The host branch expands them to nothing or plain inline; under nvcc
 * PHOENIX_COMPILER_SPECIFIC is `static` to avoid name mangling.
 */
#ifdef __CUDACC__
    /**
     * @brief TODO
     */
    #define PHOENIX_INLINE __inline__
    /**
     * @brief TODO
     */
    #define PHOENIX_COMPILER_SPECIFIC static
    /**
     * @brief TODO
     */
    #define PHOENIX_HOST_DEVICE __host__ __device__
    /**
     * @brief TODO
     */
    #define PHOENIX_DEVICE __device__
    /**
     * @brief TODO
     */
    #define PHOENIX_HOST __host__
    /**
     * @brief TODO
     */
    #define PHOENIX_GLOBAL __global__
    /**
     * @brief TODO
     */
    #define PHOENIX_RESTRICT __restrict__
    /**
     * @brief TODO
     */
    #define PHOENIX_ALIGNED( x )
#else
    /**
     * @brief TODO
     */
    #define PHOENIX_INLINE inline
    /**
     * @brief TODO
     */
    #define PHOENIX_COMPILER_SPECIFIC inline
    /**
     * @brief TODO
     */
    #define PHOENIX_HOST_DEVICE
    /**
     * @brief TODO
     */
    #define PHOENIX_DEVICE
    /**
     * @brief TODO
     */
    #define PHOENIX_HOST
    /**
     * @brief TODO
     */
    #define PHOENIX_GLOBAL
    #ifdef _MSC_VER
        /**
         * @brief TODO
         */
        #define PHOENIX_RESTRICT __restrict
    #else
        /**
         * @brief TODO
         */
        #define PHOENIX_RESTRICT __restrict__
    #endif
    /**
     * @brief TODO
     */
    #define PHOENIX_ALIGNED( x )
#endif

/**
 * @brief Scalar math helpers shared by host code.
 * @note real/imag/abs2/conjugate/mi_conjugate/arg plus `using std::` re-exports, so a call site
 * can write `Math::sqrt(x)` uniformly for real and complex arguments.
 */
namespace PHOENIX::Math {

/**
 * @brief Real part of a complex value.
 * @param[in] x [const Type::complex&] TODO
 * @return [Type::real] TODO
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real real( const Type::complex& x ) {
    return x.real();
}
/**
 * @brief Imaginary part of a complex value.
 * @param[in] x [const Type::complex&] TODO
 * @return [Type::real] TODO
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real imag( const Type::complex& x ) {
    return x.imag();
}

/**
 * @brief Real part of a real value (identity), so generic code can call real() uniformly.
 * @param[in] x [const Type::real&] TODO
 * @return [Type::real] TODO
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real real( const Type::real& x ) {
    return x;
}
/**
 * @brief Imaginary part of a real value (always zero), so generic code can call imag() uniformly.
 * @param[in] x [const Type::real&] TODO
 * @return [Type::real] TODO
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real imag( const Type::real& x ) {
    return Type::real( 0.0 );
}

/**
 * @brief Squared modulus |z|² of a complex value.
 * @param[in] x [const Type::complex&] TODO
 * @return [Type::real] TODO
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real abs2( const Type::complex& x ) {
    const auto x_real = real( x );
    const auto x_imag = imag( x );
    return x_real * x_real + x_imag * x_imag;
}

/**
 * @brief Squared magnitude of a real value.
 * @param[in] x [const Type::real] TODO
 * @return [Type::real] TODO
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real abs2( const Type::real x ) {
    return x * x;
}

/**
 * @brief Complex conjugate.
 * @param[in] z [const Type::complex] TODO
 * @return [Type::complex] TODO
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::complex conjugate( const Type::complex z ) {
    return Type::complex( real( z ), -imag( z ) );
}

/**
 * @brief -i·z.
 * @param[in] z [const Type::complex] TODO
 * @return [Type::complex] TODO
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::complex mi_conjugate( const Type::complex z ) {
    return Type::complex( imag( z ), -real( z ) );
}

/**
 * @brief Argument (phase) of a complex value.
 * @param[in] z [const Type::complex] TODO
 * @return [Type::real] TODO
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real arg( const Type::complex z ) {
    return std::arg( z );
}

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

}

/**
 * @brief Complex ordering by magnitude, so the extrema reductions and std::minmax_element can
 * rank complex values.
 * @param[in] a [const PHOENIX::Type::complex&] TODO
 * @param[in] b [const PHOENIX::Type::complex&] TODO
 * @return [bool] TODO
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE bool operator<( const PHOENIX::Type::complex& a, const PHOENIX::Type::complex& b ) {
    return PHOENIX::Math::abs2( a ) < PHOENIX::Math::abs2( b );
}
/**
 * @brief Complex ordering by magnitude (greater-than); see operator<.
 * @param[in] a [const PHOENIX::Type::complex&] TODO
 * @param[in] b [const PHOENIX::Type::complex&] TODO
 * @return [bool] TODO
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE bool operator>( const PHOENIX::Type::complex& a, const PHOENIX::Type::complex& b ) {
    return PHOENIX::Math::abs2( a ) > PHOENIX::Math::abs2( b );
}
