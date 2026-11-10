/**
 * @file fft_cuda.cpp
 * @brief cuFFT implementation of the device-FFT abstraction.
 */

#include "backend/cuda/fft_cuda.hpp"

#include <iostream>
#include <string>

#include "misc/commandline_io.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Name of one cuFFT result code.
 * cuFFT errors are a separate result channel that the CUDA runtime checks never report. cuFFT 12
 * (CUDA 13) no longer defines three of these codes, so they are guarded rather than dropped: naming
 * them unconditionally would fail to compile against CUDA 13, and the `default` arm is unreachable
 * there because those results cannot occur.
 * @param[in] result [cufftResult] TODO
 * @return [const char*] TODO
 */
const char* cufftErrorString( cufftResult result ) {
    switch ( result ) {
        case CUFFT_SUCCESS: return "CUFFT_SUCCESS";
        case CUFFT_INVALID_PLAN: return "CUFFT_INVALID_PLAN";
        case CUFFT_ALLOC_FAILED: return "CUFFT_ALLOC_FAILED";
        case CUFFT_INVALID_TYPE: return "CUFFT_INVALID_TYPE";
        case CUFFT_INVALID_VALUE: return "CUFFT_INVALID_VALUE";
        case CUFFT_INTERNAL_ERROR: return "CUFFT_INTERNAL_ERROR";
        case CUFFT_EXEC_FAILED: return "CUFFT_EXEC_FAILED";
        case CUFFT_SETUP_FAILED: return "CUFFT_SETUP_FAILED";
        case CUFFT_INVALID_SIZE: return "CUFFT_INVALID_SIZE";
        case CUFFT_UNALIGNED_DATA: return "CUFFT_UNALIGNED_DATA";
        case CUFFT_INVALID_DEVICE: return "CUFFT_INVALID_DEVICE";
        case CUFFT_NO_WORKSPACE: return "CUFFT_NO_WORKSPACE";
        case CUFFT_NOT_IMPLEMENTED: return "CUFFT_NOT_IMPLEMENTED";
        case CUFFT_NOT_SUPPORTED: return "CUFFT_NOT_SUPPORTED";
#if CUFFT_VER_MAJOR < 12
        case CUFFT_INCOMPLETE_PARAMETER_LIST: return "CUFFT_INCOMPLETE_PARAMETER_LIST";
        case CUFFT_PARSE_ERROR: return "CUFFT_PARSE_ERROR";
        case CUFFT_LICENSE_ERROR: return "CUFFT_LICENSE_ERROR";
#endif
        default: return "unknown cuFFT error";
    }
}

/**
 * @brief Aborts the run when @p result is not CUFFT_SUCCESS.
 * @param[in] result [cufftResult] TODO
 * @param[in] what [const char*] TODO
 */
void checkCufft( cufftResult result, const char* what ) {
    if ( result != CUFFT_SUCCESS )
        fatal( std::string( what ) + ": " + cufftErrorString( result ) );
}

/**
 * @brief The plan type for @p ceiling; complex has no fp16 form, so fp16 still runs C2C.
 * @param[in] ceiling [DSL::PrecisionCeiling] TODO
 * @return [cufftType] TODO
 */
cufftType fftPlanType( DSL::PrecisionCeiling ceiling ) {
    return ceiling == DSL::PrecisionCeiling::FP64 ? CUFFT_Z2Z : CUFFT_C2C;
}

/**
 * @brief The cuFFT sign flag for a transform direction.
 * @param[in] dir [Compute::Device::FFT::Direction] TODO
 * @return [int] TODO
 */
int cufftSign( Compute::Device::FFT::Direction dir ) {
    return dir == Compute::Device::FFT::Direction::inverse ? CUFFT_INVERSE : CUFFT_FORWARD;
}

template <typename Key, typename Create>
/**
 * @brief Returns the cached plan for @p key, creating it on a miss.
 * @tparam Key TODO
 * @tparam Create TODO
 * @param[in,out] cache [std::map<Key, cufftHandle>&] TODO
 * @param[in] key [const Key&] TODO
 * @param[in] create [Create&&] TODO
 * @return [cufftHandle] TODO
 * @note A failed creation aborts, so the cache only ever holds live plans.
 */
cufftHandle getOrCreatePlan( std::map<Key, cufftHandle>& cache, const Key& key, Create&& create ) {
    if ( const auto it = cache.find( key ); it != cache.end() )
        return it->second;

    cufftHandle plan = 0;
    checkCufft( create( &plan ), "Error Creating CUDA FFT Plan" );
    cache.emplace( key, plan );
    return plan;
}

/**
 * @brief Runs @p plan at the ceiling's precision; @p in aliases @p out for an in-place transform.
 * @param[in] plan [cufftHandle] TODO
 * @param[in,out] in [void*] TODO
 * @param[in,out] out [void*] TODO
 * @param[in] sign [int] TODO
 * @param[in] ceiling [DSL::PrecisionCeiling] TODO
 */
void execute( cufftHandle plan, void* in, void* out, int sign,
              DSL::PrecisionCeiling ceiling ) {
    if ( plan == 0 )
        return;
    if ( ceiling == DSL::PrecisionCeiling::FP64 )
        checkCufft( cufftExecZ2Z( plan, reinterpret_cast<cufftDoubleComplex*>( in ), reinterpret_cast<cufftDoubleComplex*>( out ), sign ), "FFT Exec" );
    else
        checkCufft( cufftExecC2C( plan, reinterpret_cast<cufftComplex*>( in ), reinterpret_cast<cufftComplex*>( out ), sign ), "FFT Exec" );
}

}

FFTCUDA::~FFTCUDA() {
    for ( auto& [ key, plan ] : plans_1d_ )
        cufftDestroy( plan );
    for ( auto& [ key, plan ] : plans_2d_ )
        cufftDestroy( plan );
}

void FFTCUDA::transform_1d( void* data, Type::uint32 n, Direction dir ) {
    const int size = static_cast<int>( n );
    const cufftHandle plan = getPlan1D( size );
    execute( plan, data, data, cufftSign( dir ), ceiling_ );
}

void FFTCUDA::transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir ) {
    const int size0 = static_cast<int>( n0 );
    const int size1 = static_cast<int>( n1 );
    const cufftHandle plan = getPlan2D( size0, size1 );
    execute( plan, in, out, cufftSign( dir ), ceiling_ );
}

cufftHandle FFTCUDA::getPlan1D( int n ) {
    return getOrCreatePlan( plans_1d_, n, [ this, n ]( cufftHandle* plan ) { return cufftPlan1d( plan, n, fftPlanType( ceiling_ ), 1 ); } );
}

cufftHandle FFTCUDA::getPlan2D( int n0, int n1 ) {
    const auto key = std::make_pair( n0, n1 );
    return getOrCreatePlan( plans_2d_, key, [ this, n0, n1 ]( cufftHandle* plan ) { return cufftPlan2d( plan, n0, n1, fftPlanType( ceiling_ ) ); } );
}

}
