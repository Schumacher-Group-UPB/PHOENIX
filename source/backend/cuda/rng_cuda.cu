#include "backend/cuda/rng_cuda.hpp"

#include "backend/cuda/jit_runtime.hpp"
#include "cuda/cuda_macro.cuh"
#include "kernel/philox.cuh"

namespace PHOENIX {

// ============================================================
// cuRAND engine kernels (AOT: the native engine's device state is cuRAND
// state, so these cannot be re-expressed as DSL kernels — D-15 keeps them as
// an opt-in that reproduces the legacy stream exactly).
// ============================================================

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

RngCUDA::RngCUDA( JitRuntime& jit, Engine engine, Type::uint32 block_size )
    : jit_( jit ), engine_( engine ), block_size_( block_size ) {}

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

// ------------------------------------------------------------------------ //
// Philox path: DSL-generated kernels (subplan 16). The (seed, step) counters
// and the amplitudes ride the JIT's per-launch scalar overrides; the noise
// buffer is a full-grid binding (geometry {count, 1, 0, 0, count}).
// ------------------------------------------------------------------------ //

void RngCUDA::launchPhiloxFill( Type::complex* buffer, Type::uint32 count, Type::real real_amp,
                                Type::real imag_amp, const std::string& prefix, bool gaussian ) {
    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );

    JitRuntime::Key key;
    key.family = gaussian ? JitRuntime::Family::RngGaussian : JitRuntime::Family::RngUniform;
    key.n = int( count );

    std::map<std::string, JitRuntime::ScalarValue> overrides;
    overrides["seed"] = { double( seed_ ), 0.0 };
    overrides["step"] = { double( step_ ), 0.0 };
    overrides["real_amp"] = { double( real_amp ), 0.0 };
    overrides["imag_amp"] = { double( imag_amp ), 0.0 };

    JitRuntime::MatrixBindings m;
    m.emplace( "buffer", DSL::SlangBuffer{ buffer, count } );
    jit_.launch( key, m, 0, grid, block, prefix.c_str(), 0, 0, &overrides );
}

void RngCUDA::launchNoiseConvolve( Type::complex* in, Type::complex* out, const Compute::Device::NoiseRequest& req,
                                   Type::real sigma, int axis, const char* prefix ) {
    const Type::uint32 count = req.width * req.height;
    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );

    JitRuntime::Key key;
    key.family = JitRuntime::Family::NoiseConvolve;
    key.axis = axis;
    key.n = int( count );

    std::map<std::string, JitRuntime::ScalarValue> overrides;
    overrides["width"] = { double( req.width ), 0.0 };
    overrides["height"] = { double( req.height ), 0.0 };
    overrides["sigma"] = { double( sigma ), 0.0 };

    JitRuntime::MatrixBindings m;
    m.emplace( "in", DSL::SlangBuffer{ in, count } );
    m.emplace( "out", DSL::SlangBuffer{ out, count } );
    jit_.launch( key, m, 0, grid, block, prefix, 0, 0, &overrides );
}

void RngCUDA::launchNoiseScale( Type::complex* buffer, Type::uint32 count, Type::real real_scale, Type::real imag_scale ) {
    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );

    JitRuntime::Key key;
    key.family = JitRuntime::Family::NoiseScale;
    key.n = int( count );

    std::map<std::string, JitRuntime::ScalarValue> overrides;
    overrides["real_scale"] = { double( real_scale ), 0.0 };
    overrides["imag_scale"] = { double( imag_scale ), 0.0 };

    JitRuntime::MatrixBindings m;
    m.emplace( "buffer", DSL::SlangBuffer{ buffer, count } );
    jit_.launch( key, m, 0, grid, block, "noise_scale", 0, 0, &overrides );
}

void RngCUDA::generatePhilox( Type::complex* buffer, Type::uint32 count, Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req ) {
    const auto whiteGaussian = [&]( Type::complex* dst, Type::real ra, Type::real ia ) {
        launchPhiloxFill( dst, count, ra, ia, "random_number_gen", true );
    };

    switch ( req.type ) {
        case Compute::Device::NoiseType::Random:
            launchPhiloxFill( buffer, count, real_amp, imag_amp, "random_number_gen", false );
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

    launchNoiseConvolve( buffer, GET_RAW_PTR( scratch_ ), req, csx, 0, "noise_conv_h" );
    launchNoiseConvolve( GET_RAW_PTR( scratch_ ), buffer, req, csy, 1, "noise_conv_v" );
    launchNoiseScale( buffer, count, real_amp / gain, imag_amp / gain );
}

} // namespace PHOENIX
