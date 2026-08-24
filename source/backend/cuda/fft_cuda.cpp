#include "backend/cuda/fft_cuda.hpp"

#include <iostream>
#include <string>

#include "misc/commandline_io.hpp"

namespace PHOENIX {

namespace {

// cuFFT errors are a distinct result channel — CHECK_CUDA_ERROR (cudaGetLastError)
// does not report them, so translate the result here.
//
// cuFFT 12 (CUDA 13) DELETED three long-deprecated enumerators —
// CUFFT_INCOMPLETE_PARAMETER_LIST, CUFFT_PARSE_ERROR and CUFFT_LICENSE_ERROR —
// so naming them unconditionally makes this file fail to compile against a
// CUDA 13 toolkit. They are guarded rather than dropped so the strings stay
// available on the 11.x/12.x toolchains that still return them; their `default`
// fallback on cuFFT 12+ is unreachable, because a result that no longer exists
// can never be returned.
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

// Reports a failed cuFFT call; returns true when `result` is an error.
bool checkCufft( cufftResult result, const char* what ) {
    if ( result == CUFFT_SUCCESS )
        return false;
    std::cout << PHOENIX::CLIO::prettyPrint( std::string( what ) + ": " + cufftErrorString( result ), PHOENIX::CLIO::Control::FullError ) << std::endl;
    return true;
}

cufftType fftPlanType( DSL::PrecisionCeiling ceiling ) {
    // Complex has no fp16 in the DSL catalog, so a fp16 ceiling still runs C2C.
    return ceiling == DSL::PrecisionCeiling::FP64 ? CUFFT_Z2Z : CUFFT_C2C;
}

int cufftSign( Compute::Device::FFT::Direction dir ) {
    return dir == Compute::Device::FFT::Direction::inverse ? CUFFT_INVERSE : CUFFT_FORWARD;
}

// Lookup-or-create a cached plan. Failed creations are reported but not cached,
// so a later call retries. Shared by the 1D and 2D paths.
template <typename Key, typename Create>
cufftHandle getOrCreatePlan( std::map<Key, cufftHandle>& cache, const Key& key, Create&& create ) {
    if ( const auto it = cache.find( key ); it != cache.end() )
        return it->second;

    cufftHandle plan = 0;
    if ( checkCufft( create( &plan ), "Error Creating CUDA FFT Plan" ) )
        return 0;
    cache.emplace( key, plan );
    return plan;
}

// Precision-dispatched transform execution; in == out for an in-place transform.
void execute( cufftHandle plan, void* in, void* out, int sign,
              DSL::PrecisionCeiling ceiling ) {
    if ( plan == 0 ) // plan creation already reported
        return;
    if ( ceiling == DSL::PrecisionCeiling::FP64 )
        checkCufft( cufftExecZ2Z( plan, reinterpret_cast<cufftDoubleComplex*>( in ), reinterpret_cast<cufftDoubleComplex*>( out ), sign ), "FFT Exec" );
    else
        checkCufft( cufftExecC2C( plan, reinterpret_cast<cufftComplex*>( in ), reinterpret_cast<cufftComplex*>( out ), sign ), "FFT Exec" );
}

} // namespace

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

} // namespace PHOENIX
