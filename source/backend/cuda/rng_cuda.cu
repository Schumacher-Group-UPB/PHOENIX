#include "backend/cuda/rng_cuda.hpp"

#include "cuda/cuda_macro.cuh"
#include "kernel/philox.cuh"

namespace PHOENIX {

// ============================================================
// Device kernels
// ============================================================

// Philox noise generation: one complex standard normal pair per element from
// the counter (element, step) under key (seed). Stateless.
PHOENIX_GLOBAL void philox_generate_noise( int i, Type::uint32 seed, Type::uint32 step, Type::complex* buffer, const Type::uint32 N, const Type::real real_amp, const Type::real imag_amp ) {
    GET_THREAD_INDEX( i, N );

    const Rng::PhiloxKey     key{ seed, 0 };
    const Rng::PhiloxCounter ctr{ (Type::uint32)i, 0, step, 0 };
    const auto               out = Rng::philox4x32_10( ctr, key );

    Type::real z0, z1;
    Rng::gaussian_pair( Rng::uniform_unit( out.c0 ), Rng::uniform_unit( out.c1 ), z0, z1 );
    buffer[i] = Type::complex( z0 * real_amp, z1 * imag_amp );
}

// cuRAND engine (legacy solver RNG): per-element curandState, initialized once
// per seed and advanced on every noise generation.
namespace {

PHOENIX_GLOBAL void initialize_random_number_generator( int i, Type::uint32 seed, curandState* state, const Type::uint32 N ) {
    GET_THREAD_INDEX( i, N );
    curand_init( seed, i, 0, &state[i] );
}

PHOENIX_GLOBAL void generate_random_numbers( int i, curandState* state, Type::complex* buffer, const Type::uint32 N, const Type::real real_amp, const Type::real imag_amp ) {
    GET_THREAD_INDEX( i, N );
    const float2 r = curand_normal2( &state[i] );
    buffer[i]      = Type::complex( r.x * real_amp, r.y * imag_amp );
}

} // namespace

// ============================================================
// RngCUDA
// ============================================================

RngCUDA::RngCUDA( Engine engine, Type::uint32 block_size )
    : engine_( engine ), block_size_( block_size ) {}

void RngCUDA::reseed( Type::uint32 seed ) {
    seed_             = seed;
    step_             = 0;
    curand_need_init_ = true;
}

void RngCUDA::generateNoise( Type::complex* buffer, Type::uint32 count, Type::real real_amp, Type::real imag_amp ) {
    if ( engine_ == Engine::Philox )
        generatePhilox( buffer, count, real_amp, imag_amp );
    else
        generateCurand( buffer, count, real_amp, imag_amp );
}

void RngCUDA::generatePhilox( Type::complex* buffer, Type::uint32 count, Type::real real_amp, Type::real imag_amp ) {
    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );
    CALL_FULL_KERNEL( philox_generate_noise, "random_number_gen", grid, block, 0, seed_, step_, buffer, count, real_amp, imag_amp );
    step_++;
}

void RngCUDA::generateCurand( Type::complex* buffer, Type::uint32 count, Type::real real_amp, Type::real imag_amp ) {
    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );

    if ( curand_need_init_ || curand_state_.size() != count ) {
        curand_state_.resize( count );
        CALL_FULL_KERNEL( initialize_random_number_generator, "random_number_init", grid, block, 0, seed_, GET_RAW_PTR( curand_state_ ), count );
        curand_need_init_ = false;
    }

    CALL_FULL_KERNEL( generate_random_numbers, "random_number_gen", grid, block, 0, GET_RAW_PTR( curand_state_ ), buffer, count, real_amp, imag_amp );
    step_++;
}

} // namespace PHOENIX
