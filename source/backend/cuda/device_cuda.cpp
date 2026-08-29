// CUDA half of the device seam (include/compute/device.hpp).
//
// Host-compiled: it uses only the CUDA *runtime* API, which cl.exe/g++ can
// include and link against directly — no nvcc needed, and no device code here.
//
// The `details` entries are the lines that used to be printed inline by
// SystemParameters::printSummary(). They live here now because they are facts
// only the CUDA backend knows how to obtain; the summary just prints whatever
// the active backend hands it.

#include "compute/device_backends.hpp"

#ifdef PHOENIX_BACKEND_CUDA

#include <cstdio>
#include <sstream>

#include <cuda_runtime.h>

namespace PHOENIX::Compute::Device::Backends {

namespace {

// Trims a double to a short, stable decimal form. std::to_string would print
// six trailing zeros on every bandwidth figure.
std::string num( double v ) {
    std::ostringstream os;
    os << v;
    return os.str();
}

// Peak theoretical bandwidth in GB/s: 2 (DDR) * clock * bus width / 8.
// CUDA 13 removed memoryClockRate/memoryBusWidth from cudaDeviceProp, so the
// same two numbers have to come from cudaDeviceGetAttribute there.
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

} // namespace

int cudaCount() {
    int n = 0;
    if ( cudaGetDeviceCount( &n ) != cudaSuccess ) return 0;
    return n;
}

Info cudaInfo( int index ) {
    cudaDeviceProp prop {};
    if ( index < 0 || cudaGetDeviceProperties( &prop, index ) != cudaSuccess )
        return { "Unknown", "", {} };

    char buf[128];
    std::snprintf( buf, sizeof( buf ), "%d SMs, %zu MiB VRAM", prop.multiProcessorCount,
                   size_t( prop.totalGlobalMem / ( 1024ull * 1024 ) ) );

    Info out{ prop.name, buf, {} };
    out.details.emplace_back( "Peak Memory Bandwidth (GB/s)", num( peakBandwidthGBs( index, prop ) ) );
    out.details.emplace_back( "Total Global Memory (GB)", num( double( prop.totalGlobalMem ) / 1024.0 / 1024.0 / 1024.0 ) );
    out.details.emplace_back( "Total L2 Memory (MB)", num( double( prop.l2CacheSize ) / 1024.0 / 1024.0 ) );
    return out;
}

int cudaSelected( int hint_index ) {
    const int n = cudaCount();
    if ( n <= 0 ) return -1;
    // CUDA honours the requested index verbatim (there is no capability that
    // could disqualify a device the way Vulkan's bufferDeviceAddress can); an
    // out-of-range request falls back to device 0, matching cudaSetDevice's
    // effective behaviour after the solver's own clamp.
    return ( hint_index >= 0 && hint_index < n ) ? hint_index : 0;
}

// Make `hint_index` the current device for the process. The --gpu validator
// (system_initialization.cpp) has already clamped the index; cudaSetDevice is
// what the solver thread and the harness used to call directly.
void cudaSelect( int hint_index ) {
    if ( hint_index >= 0 ) cudaSetDevice( hint_index );
}

} // namespace PHOENIX::Compute::Device::Backends

#endif // PHOENIX_BACKEND_CUDA
