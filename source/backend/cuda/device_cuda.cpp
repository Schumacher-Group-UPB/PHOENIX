/**
 * @file device_cuda.cpp
 * @brief CUDA half of the device seam: enumeration, per-device details and selection.
 *
 * Uses only the CUDA runtime API, so it is host-compiled; the detail rows are facts only the CUDA
 * backend can obtain, and the summary prints whatever the active backend hands it.
 */

#include "compute/device_backends.hpp"

#ifdef PHOENIX_BACKEND_CUDA

#include <cstdio>
#include <sstream>

#include "backend/cuda/cuda_availability.hpp"
#include "backend/cuda/primary_context.hpp"

#include <cuda_runtime.h>

namespace PHOENIX::Compute::Device::Backends {

namespace {

/**
 * @brief Short stable decimal form; std::to_string would print six trailing zeros.
 * @param[in] v [double] Value to format.
 * @return [std::string] Decimal text without trailing zeros.
 */
std::string num( double v ) {
    std::ostringstream os;
    os << v;
    return os.str();
}

/**
 * @brief Theoretical peak bandwidth in GB/s: 2 (DDR) * clock * bus width / 8.
 * CUDA 13 removed memoryClockRate from cudaDeviceProp, so the two numbers come from
 * cudaDeviceGetAttribute there, which also keeps both reads in one form.
 * @param[in] index [int] CUDA device ordinal.
 * @param[in] prop [const cudaDeviceProp&] Properties of that device; read for the clock and bus width before CUDA 13, unused from CUDA 13.
 * @return [double] Peak bandwidth in GB/s; 0 when the clock or bus width reads as 0.
 */
double peakBandwidthGBs( int index, const cudaDeviceProp& prop ) {
#if defined( CUDART_VERSION ) && ( CUDART_VERSION >= 13000 )
    (void)prop;
    int clock_khz = 0, bus_bits = 0;
    cudaDeviceGetAttribute( &clock_khz, cudaDevAttrMemoryClockRate, index );
    cudaDeviceGetAttribute( &bus_bits, cudaDevAttrGlobalMemoryBusWidth, index );
    return 2.0 * double( clock_khz ) * ( double( bus_bits ) / 8.0 ) / 1.0e6;
#else
    (void)index;
    return 2.0 * double( prop.memoryClockRate ) * ( prop.memoryBusWidth / 8 ) / 1.0e6;
#endif
}

}

int cudaCount() {
    if ( !CUDA::runtimeAvailable() ) return 0;
    int n = 0;
    if ( cudaGetDeviceCount( &n ) != cudaSuccess ) return 0;
    return n;
}

Info cudaInfo( int index ) {
    if ( !CUDA::runtimeAvailable() ) return { "Unknown", "CUDA runtime not found", {} };
    cudaDeviceProp prop {};
    if ( index < 0 || cudaGetDeviceProperties( &prop, index ) != cudaSuccess )
        return { "Unknown", "", {} };

    char buf[128];
    std::snprintf( buf, sizeof( buf ), "%d SMs, %zu MiB VRAM", prop.multiProcessorCount,
                   size_t( prop.totalGlobalMem / ( 1024ull * 1024 ) ) );

    Info out{ prop.name, buf, {} };

    int driver = 0, runtime = 0;
    if ( cudaDriverGetVersion( &driver ) == cudaSuccess && driver > 0 ) {
        char dbuf[32];
        std::snprintf( dbuf, sizeof( dbuf ), "%d.%d", driver / 1000, ( driver % 1000 ) / 10 );
        out.details.emplace_back( "Driver Version", dbuf );
    }
    if ( cudaRuntimeGetVersion( &runtime ) == cudaSuccess && runtime > 0 ) {
        char rbuf[32];
        std::snprintf( rbuf, sizeof( rbuf ), "%d.%d", runtime / 1000, ( runtime % 1000 ) / 10 );
        out.details.emplace_back( "Runtime Version", rbuf );
    }

    out.details.emplace_back( "Memory bandwidth (datasheet, GB/s)", num( peakBandwidthGBs( index, prop ) ) );
    out.details.emplace_back( "Total Global Memory (GB)", num( double( prop.totalGlobalMem ) / 1024.0 / 1024.0 / 1024.0 ) );
    out.details.emplace_back( "Total L2 Memory (MB)", num( double( prop.l2CacheSize ) / 1024.0 / 1024.0 ) );
    return out;
}

int cudaSelected( int hint_index ) {
    if ( !CUDA::runtimeAvailable() ) return -1;
    const int n = cudaCount();
    if ( n <= 0 ) return -1;
    return ( hint_index >= 0 && hint_index < n ) ? hint_index : 0;
}

void cudaSelect( int hint_index ) {
    if ( !CUDA::runtimeAvailable() ) return;
    if ( hint_index >= 0 ) cudaSetDevice( hint_index );
}

void cudaBindCurrentThread( int hint_index ) {
    if ( !CUDA::runtimeAvailable() ) return;
    PHOENIX::CUDA::bindCurrentThread( hint_index );
}

}

#endif
