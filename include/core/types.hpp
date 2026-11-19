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
 * @brief Host unsigned size type used for counts and byte sizes.
 */
using ulong = size_t;        ///< Host unsigned size type.
/**
 * @brief Host 32-bit unsigned integer type.
 */
using uint32 = unsigned int; ///< Host 32-bit unsigned type.

/**
 * @brief Host-side matrix storage.
 * @tparam T Element type stored in the vector.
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
     * @brief Forces inlining of the annotated function (`__inline__` under nvcc, `inline` otherwise).
     */
    #define PHOENIX_INLINE __inline__
    /**
     * @brief Linkage specifier for compiler-dependent helpers (`static` under nvcc, `inline` otherwise).
     */
    #define PHOENIX_COMPILER_SPECIFIC static
    /**
     * @brief Marks a function callable from both host and device code under nvcc; empty otherwise.
     */
    #define PHOENIX_HOST_DEVICE __host__ __device__
    /**
     * @brief Marks a function callable from device code only under nvcc; empty otherwise.
     */
    #define PHOENIX_DEVICE __device__
    /**
     * @brief Marks a function callable from host code only under nvcc; empty otherwise.
     */
    #define PHOENIX_HOST __host__
    /**
     * @brief Marks a CUDA kernel entry point under nvcc; empty otherwise.
     */
    #define PHOENIX_GLOBAL __global__
    /**
     * @brief Pointer aliasing qualifier (`__restrict__`) asserting that annotated pointers do not overlap.
     */
    #define PHOENIX_RESTRICT __restrict__
    /**
     * @brief Alignment attribute placeholder; expands to nothing under nvcc.
     */
    #define PHOENIX_ALIGNED( x )
#else
    /**
     * @brief Forces inlining of the annotated function (`inline` for non-CUDA compilers).
     */
    #define PHOENIX_INLINE inline
    /**
     * @brief Linkage specifier for compiler-dependent helpers (`inline` for non-CUDA compilers).
     */
    #define PHOENIX_COMPILER_SPECIFIC inline
    /**
     * @brief Host/device annotation; empty for non-CUDA compilers.
     */
    #define PHOENIX_HOST_DEVICE
    /**
     * @brief Device annotation; empty for non-CUDA compilers.
     */
    #define PHOENIX_DEVICE
    /**
     * @brief Host annotation; empty for non-CUDA compilers.
     */
    #define PHOENIX_HOST
    /**
     * @brief Kernel annotation; empty for non-CUDA compilers.
     */
    #define PHOENIX_GLOBAL
    #ifdef _MSC_VER
        /**
         * @brief Pointer aliasing qualifier (`__restrict`) for MSVC.
         */
        #define PHOENIX_RESTRICT __restrict
    #else
        /**
         * @brief Pointer aliasing qualifier (`__restrict__`) for GCC and Clang.
         */
        #define PHOENIX_RESTRICT __restrict__
    #endif
    /**
     * @brief Alignment attribute placeholder; expands to nothing.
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
 * @param[in] x [const Type::complex&] Complex value.
 * @return [Type::real] Real part of `x`.
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real real( const Type::complex& x ) {
    return x.real();
}
/**
 * @brief Imaginary part of a complex value.
 * @param[in] x [const Type::complex&] Complex value.
 * @return [Type::real] Imaginary part of `x`.
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real imag( const Type::complex& x ) {
    return x.imag();
}

/**
 * @brief Real part of a real value (identity), so generic code can call real() uniformly.
 * @param[in] x [const Type::real&] Real value.
 * @return [Type::real] `x` unchanged.
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real real( const Type::real& x ) {
    return x;
}
/**
 * @brief Imaginary part of a real value (always zero), so generic code can call imag() uniformly.
 * @param[in] x [const Type::real&] Real value, ignored.
 * @return [Type::real] Zero.
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real imag( const Type::real& x ) {
    return Type::real( 0.0 );
}

/**
 * @brief Squared modulus |z|² of a complex value.
 * @param[in] x [const Type::complex&] Complex value.
 * @return [Type::real] `Re(x)^2 + Im(x)^2`.
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real abs2( const Type::complex& x ) {
    const auto x_real = real( x );
    const auto x_imag = imag( x );
    return x_real * x_real + x_imag * x_imag;
}

/**
 * @brief Squared magnitude of a real value.
 * @param[in] x [const Type::real] Real value.
 * @return [Type::real] `x * x`.
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real abs2( const Type::real x ) {
    return x * x;
}

/**
 * @brief Complex conjugate.
 * @param[in] z [const Type::complex] Complex value.
 * @return [Type::complex] `conj(z)`, i.e. `(Re z, -Im z)`.
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::complex conjugate( const Type::complex z ) {
    return Type::complex( real( z ), -imag( z ) );
}

/**
 * @brief -i·z.
 * @param[in] z [const Type::complex] Complex value.
 * @return [Type::complex] `-i * z`, i.e. `(Im z, -Re z)`.
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::complex mi_conjugate( const Type::complex z ) {
    return Type::complex( imag( z ), -real( z ) );
}

/**
 * @brief Argument (phase) of a complex value.
 * @param[in] z [const Type::complex] Complex value.
 * @return [Type::real] Phase angle of `z` in radians, in `(-pi, pi]`.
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
 * @param[in] a [const PHOENIX::Type::complex&] Left operand.
 * @param[in] b [const PHOENIX::Type::complex&] Right operand.
 * @return [bool] `true` when `|a|^2 < |b|^2`.
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE bool operator<( const PHOENIX::Type::complex& a, const PHOENIX::Type::complex& b ) {
    return PHOENIX::Math::abs2( a ) < PHOENIX::Math::abs2( b );
}
/**
 * @brief Complex ordering by magnitude (greater-than); see operator<.
 * @param[in] a [const PHOENIX::Type::complex&] Left operand.
 * @param[in] b [const PHOENIX::Type::complex&] Right operand.
 * @return [bool] `true` when `|a|^2 > |b|^2`.
 */
PHOENIX_HOST_DEVICE static PHOENIX_INLINE bool operator>( const PHOENIX::Type::complex& a, const PHOENIX::Type::complex& b ) {
    return PHOENIX::Math::abs2( a ) > PHOENIX::Math::abs2( b );
}
