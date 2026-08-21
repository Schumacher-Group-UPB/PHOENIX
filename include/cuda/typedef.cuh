#pragma once

/**
 * This file defines the PHOENIX type system and preprocessor macros. It is
 * included by both nvcc-compiled translation units (`.cu` and kernel headers,
 * where `__CUDACC__` is defined) and host-compiler translation units (plain
 * `.cpp` compiled by cl.exe/g++, where `__CUDACC__` is NOT defined).
 *
 * The host path must not pull in any CUDA headers (cuda_runtime.h, curand,
 * device_launch_parameters.h, ...) so host-only code (system parsing, file I/O,
 * envelopes, GUI, analysis) compiles with the host compiler. Host code gets the
 * scalar types (Type::real/complex/host_vector) and the CUDA:: math helpers;
 * device-only types and kernel macros are confined to the __CUDACC__ branch.
 *
 * When compiled by nvcc, this is effectively the single CUDA path — the former
 * USE_CPU branch was removed with the CPU/OpenMP backend.
 */

#ifdef __CUDACC__
    // Include the required CUDA headers
    #include <cuda_runtime_api.h> // cudaMalloc, cudaMemcpy, etc.
    #include <cuda.h>
    #include <device_launch_parameters.h>
    #include <cuda_runtime.h>
    #include "cuda/helper_cuda.h"

    // We use Thrust for most of the type definitions on the GPU
    // Complex Host and Device Numbers
    #include <thrust/complex.h>
    #include <thrust/functional.h>
    #include <thrust/host_vector.h>
    #include <thrust/device_vector.h>
    #include <thrust/copy.h>
    #include <thrust/device_ptr.h>
    #include <thrust/transform.h>
    #include <thrust/extrema.h>
    #include <curand_kernel.h>

    // Define Helper Macro so we dont always have to use "ifneq __CUDACC__"
    #define USE_CUDA
#else
    // Host-compiler path: host-safe Thrust headers only. thrust::complex and
    // thrust::host_vector are header-only and compile under any host compiler,
    // keeping Type::complex / Type::host_vector identical on host and device.
    #include <thrust/complex.h>
    #include <thrust/functional.h>
    #include <thrust/host_vector.h>
    #include <thrust/extrema.h>
#endif

#include <cmath>

namespace PHOENIX::Type {

// Real Numbers. The HOST side is always fp64 (single source of truth) — the
// build's -DPRECISION no longer selects a host scalar type. The DEVICE
// precision is a runtime choice: each matrix carries its own device element
// type (DSL::VectorType) and the JIT kernels compile at the run's precision
// ceiling (--precision). Host->device syncs convert (demote/widen) as needed.
using real = double;

// Complex numbers (host and device)
using complex = thrust::complex<real>;

using ulong = size_t;
using uint32 = unsigned int;

// Host and Device Matrix.
template <typename T>
using host_vector = thrust::host_vector<T>;

#ifdef __CUDACC__
template <typename T>
using device_vector = thrust::device_vector<T>;

// Random Generator States and Streams
// curandState powers the optional cuRAND RNG engine; the default Philox engine
// is stateless and needs no state type.
using cuda_random_state = curandState;
using stream_t = cudaStream_t;
#endif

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
 * Basic Operators for cuComplex and cuDoubleComplex GPU types
 */

namespace PHOENIX::CUDA {

// Define real() and imag() for the GPU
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
    return thrust::arg( z );
}

// Some Functions require thrust::__ to be called instead of std::__
// We define those functions here. Simply "using x" in our own namespace
// will map the function to CUDA::x. Very interesting mechanic.
using std::atan2;
using thrust::abs;
using thrust::cos;
using thrust::exp;
using thrust::log;
using thrust::max;
using thrust::min;
using thrust::pow;
using thrust::sin;
using thrust::sqrt;
using thrust::tan;
// special case sqrt for regular floats
PHOENIX_HOST_DEVICE static PHOENIX_INLINE Type::real sqrt( const Type::real x ) {
    return std::sqrt( x );
}

} // namespace PHOENIX::CUDA

// Overload the "<" and ">" operators for complex numbers. We use abs2 for comparison.
PHOENIX_HOST_DEVICE static PHOENIX_INLINE bool operator<( const PHOENIX::Type::complex& a, const PHOENIX::Type::complex& b ) {
    //return PHOENIX::CUDA::real(a)+PHOENIX::CUDA::imag(a) < PHOENIX::CUDA::real(b)+PHOENIX::CUDA::imag(b);
    return PHOENIX::CUDA::abs2( a ) < PHOENIX::CUDA::abs2( b );
}
PHOENIX_HOST_DEVICE static PHOENIX_INLINE bool operator>( const PHOENIX::Type::complex& a, const PHOENIX::Type::complex& b ) {
    //return PHOENIX::CUDA::real(a)+PHOENIX::CUDA::imag(a) > PHOENIX::CUDA::real(b)+PHOENIX::CUDA::imag(b);
    return PHOENIX::CUDA::abs2( a ) > PHOENIX::CUDA::abs2( b );
}
