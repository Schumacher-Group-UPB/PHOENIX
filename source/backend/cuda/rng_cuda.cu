#include "backend/cuda/rng_cuda.hpp"

#include "cuda/cuda_macro.cuh"
#include "kernel/philox.cuh"

namespace PHOENIX {

// ============================================================
// Device kernels
// ============================================================

// Philox noise generation, Gaussian: one complex standard normal pair per
// element from the counter (element, step) under key (seed). Stateless.
PHOENIX_GLOBAL void philox_fill_gaussian( int i, Type::uint32 seed, Type::uint32 step, Type::complex* buffer, const Type::uint32 N, const Type::real real_amp, const Type::real imag_amp ) {
    GET_THREAD_INDEX( i, N );

    const Rng::PhiloxKey     key{ seed, 0 };
    const Rng::PhiloxCounter ctr{ (Type::uint32)i, 0, step, 0 };
    const auto               out = Rng::philox4x32_10( ctr, key );

    Type::real z0, z1;
    Rng::gaussian_pair( Rng::uniform_unit( out.c0 ), Rng::uniform_unit( out.c1 ), z0, z1 );
    buffer[i] = Type::complex( z0 * real_amp, z1 * imag_amp );
}

// Philox noise generation, uniform: each channel uniform in [-amp, +amp].
PHOENIX_GLOBAL void philox_fill_uniform( int i, Type::uint32 seed, Type::uint32 step, Type::complex* buffer, const Type::uint32 N, const Type::real real_amp, const Type::real imag_amp ) {
    GET_THREAD_INDEX( i, N );

    const Rng::PhiloxKey     key{ seed, 0 };
    const Rng::PhiloxCounter ctr{ (Type::uint32)i, 0, step, 0 };
    const auto               out = Rng::philox4x32_10( ctr, key );

    buffer[i] = Type::complex( Rng::uniform_signed( out.c0 ) * real_amp, Rng::uniform_signed( out.c1 ) * imag_amp );
}

// Separable Gaussian convolution, one pass (horizontal or vertical) with
// clamped (zero-flux) borders. Complex field: real/imag channels are
// convolved identically. Kernel weights are computed inline so no kernel
// buffer is transferred.
enum class ConvPass { Horizontal, Vertical };
template <ConvPass Pass>
PHOENIX_GLOBAL void noise_convolve( int i, const Type::complex* in, Type::complex* out, Type::uint32 W, Type::uint32 H, Type::real sigma ) {
    GET_THREAD_INDEX( i, W * H );

    const Type::uint32 row = i / W;
    const Type::uint32 col = i % W;
    const int          r   = Rng::gaussianKernelRadius( sigma );

    Type::real wsum = 0;
    for ( int k = -r; k <= r; ++k )
        wsum += Rng::gaussianKernelWeight( sigma, k );

    Type::complex acc{};
    for ( int k = -r; k <= r; ++k ) {
        const Type::real w = Rng::gaussianKernelWeight( sigma, k ) / wsum;
        if constexpr ( Pass == ConvPass::Horizontal ) {
            const int pos = (int)col + k;
            const int c   = pos < 0 ? 0 : ( pos >= (int)W ? (int)W - 1 : pos );
            acc += w * in[row * W + c];
        } else {
            const int pos = (int)row + k;
            const int rr  = pos < 0 ? 0 : ( pos >= (int)H ? (int)H - 1 : pos );
            acc += w * in[rr * W + col];
        }
    }
    out[i] = acc;
}

// In-place per-channel rescale of the convolved field.
PHOENIX_GLOBAL void noise_scale( int i, Type::complex* buffer, const Type::uint32 N, const Type::real real_scale, const Type::real imag_scale ) {
    GET_THREAD_INDEX( i, N );
    buffer[i] = Type::complex( CUDA::real( buffer[i] ) * real_scale, CUDA::imag( buffer[i] ) * imag_scale );
}

// cuRAND engine (legacy solver RNG): per-element curandState, initialized once
// per seed and advanced on every noise generation.
namespace {

PHOENIX_GLOBAL void initialize_random_number_generator( int i, Type::uint32 seed, curandState* state, const Type::uint32 N ) {
    GET_THREAD_INDEX( i, N );
    curand_init( seed, i, 0, &state[i] );
}

PHOENIX_GLOBAL void curand_fill_gaussian( int i, curandState* state, Type::complex* buffer, const Type::uint32 N, const Type::real real_amp, const Type::real imag_amp ) {
    GET_THREAD_INDEX( i, N );
    const float2 r = curand_normal2( &state[i] );
    buffer[i]      = Type::complex( r.x * real_amp, r.y * imag_amp );
}

PHOENIX_GLOBAL void curand_fill_uniform( int i, curandState* state, Type::complex* buffer, const Type::uint32 N, const Type::real real_amp, const Type::real imag_amp ) {
    GET_THREAD_INDEX( i, N );
    const float u0 = curand_uniform( &state[i] );
    const float u1 = curand_uniform( &state[i] );
    buffer[i]      = Type::complex( ( 2.0f * u0 - 1.0f ) * real_amp, ( 2.0f * u1 - 1.0f ) * imag_amp );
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

void RngCUDA::generateNoise( Type::complex* buffer, Type::uint32 count, Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req ) {
    if ( engine_ == Engine::Philox )
        generatePhilox( buffer, count, real_amp, imag_amp, req );
    else
        generateCurand( buffer, count, real_amp, imag_amp, req );
}

void RngCUDA::generatePhilox( Type::complex* buffer, Type::uint32 count, Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req ) {
    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );
    const auto whiteGaussian = [&]( Type::complex* dst, Type::real ra, Type::real ia ) {
        CALL_FULL_KERNEL( philox_fill_gaussian, "random_number_gen", grid, block, 0, seed_, step_, dst, count, ra, ia );
    };

    switch ( req.type ) {
        case Compute::Device::NoiseType::Random:
            CALL_FULL_KERNEL( philox_fill_uniform, "random_number_gen", grid, block, 0, seed_, step_, buffer, count, real_amp, imag_amp );
            break;
        case Compute::Device::NoiseType::Correlated:
            generateCorrelated( buffer, count, real_amp, imag_amp, req, whiteGaussian );
            break;
        default:
            whiteGaussian( buffer, real_amp, imag_amp );
            break;
    }
    step_++;
}

void RngCUDA::generateCurand( Type::complex* buffer, Type::uint32 count, Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req ) {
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
            CALL_FULL_KERNEL( curand_fill_uniform, "random_number_gen", grid, block, 0, state, buffer, count, real_amp, imag_amp );
            break;
        case Compute::Device::NoiseType::Correlated: {
            const auto whiteGaussian = [&]( Type::complex* dst, Type::real ra, Type::real ia ) {
                CALL_FULL_KERNEL( curand_fill_gaussian, "random_number_gen", grid, block, 0, state, dst, count, ra, ia );
            };
            generateCorrelated( buffer, count, real_amp, imag_amp, req, whiteGaussian );
            break;
        }
        default:
            CALL_FULL_KERNEL( curand_fill_gaussian, "random_number_gen", grid, block, 0, state, buffer, count, real_amp, imag_amp );
            break;
    }
    step_++;
}

template <typename WhiteFn>
void RngCUDA::generateCorrelated( Type::complex* buffer, Type::uint32 count, Type::real real_amp, Type::real imag_amp,
                                  const Compute::Device::NoiseRequest& req, WhiteFn&& white ) {
    const Type::real sx = req.correlation_length / req.dx;
    const Type::real sy = req.correlation_length / req.dy;

    // Sub-pixel correlation: fall back to plain Gaussian (matches the host RNG).
    if ( sx < Type::real( 0.5 ) && sy < Type::real( 0.5 ) ) {
        white( buffer, real_amp, imag_amp );
        return;
    }

    const Type::real csx = CUDA::max( Type::real( 0.5 ), sx );
    const Type::real csy = CUDA::max( Type::real( 0.5 ), sy );
    const Type::real gain = Rng::gaussianKernelGain( csx ) * Rng::gaussianKernelGain( csy );

    // White unit normals -> separable convolution -> rescale to the amplitude.
    white( buffer, Type::real( 1 ), Type::real( 1 ) );
    if ( scratch_.size() != count ) scratch_.resize( count );

    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );
    CALL_FULL_KERNEL( noise_convolve<ConvPass::Horizontal>, "noise_conv_h", grid, block, 0, buffer, GET_RAW_PTR( scratch_ ), req.width, req.height, csx );
    CALL_FULL_KERNEL( noise_convolve<ConvPass::Vertical>, "noise_conv_v", grid, block, 0, GET_RAW_PTR( scratch_ ), buffer, req.width, req.height, csy );
    CALL_FULL_KERNEL( noise_scale, "noise_scale", grid, block, 0, buffer, count, real_amp / gain, imag_amp / gain );
}

} // namespace PHOENIX
