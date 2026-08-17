#include "cuda/typedef.cuh"
#include "kernel/kernel_compute.cuh"

PHOENIX_GLOBAL void PHOENIX::Kernel::initialize_random_number_generator( int i, Type::uint32 seed, Type::cuda_random_state* state, const Type::uint32 N ) {
    GET_THREAD_INDEX( i, N );
    curand_init( seed, i, 0, &state[i] );
}

PHOENIX_GLOBAL void PHOENIX::Kernel::generate_random_numbers( int i, Type::cuda_random_state* state, Type::complex* buffer, const Type::uint32 N, const Type::real real_amp, const Type::real imag_amp ) {
    GET_THREAD_INDEX( i, N );
    float2 r = curand_normal2( &state[i] );
    buffer[i] = Type::complex( r.x * real_amp, r.y * imag_amp );
}