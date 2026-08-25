#include "backend/cuda/rng_cuda.hpp"

#include <thrust/complex.h> // (was reaching this via the old cuda/typedef.cuh)

#include "backend/kernel_runtime.hpp"
#include "backend/cuda/launch_shape_cuda.hpp"
#include "backend/cuda/cuda_macro.cuh"
#include "kernel/philox.hpp"

namespace PHOENIX {

// ============================================================
// cuRAND engine kernels (AOT: the native engine's device state is cuRAND
// state, so these cannot be re-expressed as DSL kernels — they are kept as an
// opt-in that reproduces the legacy stream exactly).
// ============================================================

namespace {

PHOENIX_GLOBAL void initialize_random_number_generator( int i, Type::uint32 seed, curandState* state, const Type::uint32 N ) {
    GET_THREAD_INDEX( i, N );
    curand_init( seed, i, 0, &state[i] );
}

// cuRAND fill kernels are templated on the DEVICE complex element type (the
// run's complex ceiling: Complex32 -> thrust::complex<float>, Complex64 ->
// thrust::complex<double>). A backend's native RNG must offer every type its
// buffers can carry.
template <typename C>
PHOENIX_GLOBAL void curand_fill_gaussian( int i, curandState* state, C* buffer, const Type::uint32 N, const Type::real real_amp, const Type::real imag_amp ) {
    GET_THREAD_INDEX( i, N );
    const float2 r = curand_normal2( &state[i] );
    buffer[i]      = C( r.x * (float)real_amp, r.y * (float)imag_amp );
}

template <typename C>
PHOENIX_GLOBAL void curand_fill_uniform( int i, curandState* state, C* buffer, const Type::uint32 N, const Type::real real_amp, const Type::real imag_amp ) {
    GET_THREAD_INDEX( i, N );
    const float u0 = curand_uniform( &state[i] );
    const float u1 = curand_uniform( &state[i] );
    buffer[i]      = C( ( 2.0f * u0 - 1.0f ) * (float)real_amp, ( 2.0f * u1 - 1.0f ) * (float)imag_amp );
}

} // namespace

// ============================================================
// RngCUDA
// ============================================================

// Dispatch a cuRAND fill kernel over `buffer` (a device complex field of type
// `elem`) at the device precision. The legacy stream is exactly reproduced at
// fp64 (the pre-subplan-18 behavior); fp32 runs the same arithmetic in float.
void RngCUDA::fillCurandFill( DSL::VectorType elem, curandState* state, void* buffer,
                              Type::uint32 count, Type::real real_amp, Type::real imag_amp, bool gaussian ) {
    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );
    if ( elem == DSL::VectorType::Complex32 ) {
        auto* dst = static_cast<thrust::complex<float>*>( buffer );
        if ( gaussian ) {
            CALL_FULL_KERNEL( curand_fill_gaussian<thrust::complex<float>>, "random_number_gen", grid, block, 0, state, dst, count, real_amp, imag_amp );
        } else {
            CALL_FULL_KERNEL( curand_fill_uniform<thrust::complex<float>>, "random_number_gen", grid, block, 0, state, dst, count, real_amp, imag_amp );
        }
    } else {
        auto* dst = static_cast<thrust::complex<double>*>( buffer );
        if ( gaussian ) {
            CALL_FULL_KERNEL( curand_fill_gaussian<thrust::complex<double>>, "random_number_gen", grid, block, 0, state, dst, count, real_amp, imag_amp );
        } else {
            CALL_FULL_KERNEL( curand_fill_uniform<thrust::complex<double>>, "random_number_gen", grid, block, 0, state, dst, count, real_amp, imag_amp );
        }
    }
}

// ============================================================
// RngCUDA
// ============================================================

RngCUDA::RngCUDA( KernelRuntime& jit, Dispatcher& dispatcher, Engine engine, Type::uint32 block_size )
    : RngPhilox( jit, dispatcher, block_size ), engine_( engine ) {}

void RngCUDA::reseed( Type::uint32 seed ) {
    RngPhilox::reseed( seed );
    curand_need_init_ = true;
}

void RngCUDA::generateNoise( void* buffer, Type::uint32 count, DSL::VectorType elem, Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req ) {
    if ( engine_ == Engine::Philox )
        generatePhilox( buffer, count, elem, real_amp, imag_amp, req );
    else
        generateCurand( buffer, count, elem, real_amp, imag_amp, req );
}


void RngCUDA::generateCurand( void* buffer, Type::uint32 count, DSL::VectorType elem, Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req ) {
    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );

    if ( curand_need_init_ || curand_state_.size() != count ) {
        curand_state_.resize( count );
        CALL_FULL_KERNEL( initialize_random_number_generator, "random_number_init", grid, block, 0, seed_, GET_RAW_PTR( curand_state_ ), count );
        curand_need_init_ = false;
    }
    auto state = GET_RAW_PTR( curand_state_ );

    switch ( req.type ) {
        case Compute::Device::NoiseType::Random:
            fillCurandFill( elem, state, buffer, count, real_amp, imag_amp, /*gaussian=*/false );
            break;
        case Compute::Device::NoiseType::Correlated: {
            const auto whiteGaussian = [&]( void* dst, Type::real ra, Type::real ia ) {
                fillCurandFill( elem, state, dst, count, ra, ia, /*gaussian=*/true );
            };
            generateCorrelated( buffer, count, elem, real_amp, imag_amp, req, whiteGaussian );
            break;
        }
        default:
            fillCurandFill( elem, state, buffer, count, real_amp, imag_amp, /*gaussian=*/true );
            break;
    }
    step_++;
}


} // namespace PHOENIX
