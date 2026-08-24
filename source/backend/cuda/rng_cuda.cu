#include "backend/cuda/rng_cuda.hpp"

#include "backend/kernel_runtime.hpp"
#include "backend/cuda/launch_shape_cuda.hpp"
#include "cuda/cuda_macro.cuh"
#include "kernel/philox.cuh"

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
    : jit_( jit ), dispatcher_( dispatcher ), engine_( engine ), block_size_( block_size ) {}

void RngCUDA::reseed( Type::uint32 seed ) {
    seed_             = seed;
    step_             = 0;
    curand_need_init_ = true;
}

void RngCUDA::generateNoise( void* buffer, Type::uint32 count, DSL::VectorType elem, Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req ) {
    if ( engine_ == Engine::Philox )
        generatePhilox( buffer, count, elem, real_amp, imag_amp, req );
    else
        generateCurand( buffer, count, elem, real_amp, imag_amp, req );
}

// ------------------------------------------------------------------------ //
// Philox path: DSL-generated kernels. The (seed, step) counters and the
// amplitudes ride the JIT's per-launch scalar overrides; the noise buffer is a
// full-grid binding (geometry {count, 1, 0, 0, count}).
// ------------------------------------------------------------------------ //

void RngCUDA::launchPhiloxFill( void* buffer, Type::uint32 count, Type::real real_amp,
                                Type::real imag_amp, const std::string& prefix, bool gaussian ) {
    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );

    KernelRuntime::Key key;
    key.family = gaussian ? KernelRuntime::Family::RngGaussian : KernelRuntime::Family::RngUniform;
    key.n = int( count );

    std::map<std::string, KernelRuntime::ScalarValue> overrides;
    overrides["seed"] = { double( seed_ ), 0.0 };
    overrides["step"] = { double( step_ ), 0.0 };
    overrides["real_amp"] = { double( real_amp ), 0.0 };
    overrides["imag_amp"] = { double( imag_amp ), 0.0 };

    KernelRuntime::MatrixBindings m;
    m.emplace( "buffer", DSL::SlangBuffer{ buffer, count } );
    jit_.launch( key, m, 0, toShape( grid, block ), prefix.c_str(), 0, 0, &overrides );
}

void RngCUDA::launchNoiseConvolve( void* in, void* out, const Compute::Device::NoiseRequest& req,
                                   Type::real sigma, int axis, const char* prefix ) {
    const Type::uint32 count = req.width * req.height;
    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );

    KernelRuntime::Key key;
    key.family = KernelRuntime::Family::NoiseConvolve;
    key.axis = axis;
    key.n = int( count );

    std::map<std::string, KernelRuntime::ScalarValue> overrides;
    overrides["width"] = { double( req.width ), 0.0 };
    overrides["height"] = { double( req.height ), 0.0 };
    overrides["sigma"] = { double( sigma ), 0.0 };

    KernelRuntime::MatrixBindings m;
    m.emplace( "in", DSL::SlangBuffer{ in, count } );
    m.emplace( "out", DSL::SlangBuffer{ out, count } );
    jit_.launch( key, m, 0, toShape( grid, block ), prefix, 0, 0, &overrides );
}

void RngCUDA::launchNoiseScale( void* buffer, Type::uint32 count, Type::real real_scale, Type::real imag_scale ) {
    const dim3 block( block_size_, 1, 1 );
    const dim3 grid( ( count + block.x - 1 ) / block.x, 1, 1 );

    KernelRuntime::Key key;
    key.family = KernelRuntime::Family::NoiseScale;
    key.n = int( count );

    std::map<std::string, KernelRuntime::ScalarValue> overrides;
    overrides["real_scale"] = { double( real_scale ), 0.0 };
    overrides["imag_scale"] = { double( imag_scale ), 0.0 };

    KernelRuntime::MatrixBindings m;
    m.emplace( "buffer", DSL::SlangBuffer{ buffer, count } );
    jit_.launch( key, m, 0, toShape( grid, block ), "noise_scale", 0, 0, &overrides );
}

void RngCUDA::generatePhilox( void* buffer, Type::uint32 count, DSL::VectorType elem, Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req ) {
    // The Philox DSL kernels resolve their buffer type at the run's precision
    // ceiling, which is exactly `elem` (the matrix's device complex type), so
    // the void* buffer is bound as-is.
    const auto whiteGaussian = [&]( void* dst, Type::real ra, Type::real ia ) {
        launchPhiloxFill( dst, count, ra, ia, "random_number_gen", true );
    };

    switch ( req.type ) {
        case Compute::Device::NoiseType::Random:
            launchPhiloxFill( buffer, count, real_amp, imag_amp, "random_number_gen", false );
            break;
        case Compute::Device::NoiseType::Correlated:
            generateCorrelated( buffer, count, elem, real_amp, imag_amp, req, whiteGaussian );
            break;
        default:
            whiteGaussian( buffer, real_amp, imag_amp );
            break;
    }
    step_++;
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

template <typename WhiteFn>
void RngCUDA::generateCorrelated( void* buffer, Type::uint32 count, DSL::VectorType elem,
                                  Type::real real_amp, Type::real imag_amp,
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

    // The scratch buffer must match the noise buffer's element type (the DSL
    // convolve kernels resolve at the run ceiling = elem).
    if ( !scratch_.devicePtr() || scratch_.count() != count || scratch_.elem() != elem )
        scratch_.construct( dispatcher_, elem, count, "rng_scratch", BufferPersistence::PersistentDevice );

    // White unit normals -> separable convolution -> rescale to the amplitude.
    white( buffer, Type::real( 1 ), Type::real( 1 ) );
    launchNoiseConvolve( buffer, scratch_.devicePtr(), req, csx, 0, "noise_conv_h" );
    launchNoiseConvolve( scratch_.devicePtr(), buffer, req, csy, 1, "noise_conv_v" );
    launchNoiseScale( buffer, count, real_amp / gain, imag_amp / gain );
}

} // namespace PHOENIX
