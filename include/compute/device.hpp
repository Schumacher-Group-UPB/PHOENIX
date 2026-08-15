#pragma once

#include <cstdio>
#include <string>

#ifndef USE_CPU
#include <cuda_runtime.h>
#endif

// Backend-neutral device enumeration. This is the B234 seam: the GUI and any
// consumer ask the backend how many compute devices exist and what they are,
// without including CUDA headers directly. CUDA is implemented here; CPU-only
// builds report no devices, and other backends (Vulkan, ...) slot in during B234.
namespace PHOENIX::Compute::Device {

struct Info {
    std::string name;        // e.g. "NVIDIA GeForce RTX 3070"
    std::string description; // e.g. "46 SMs, 8192 MiB VRAM"
};

// Number of usable compute devices (0 on CPU-only builds or when no CUDA
// device is present).
inline int count() {
#ifndef USE_CPU
    int n = 0;
    if ( cudaGetDeviceCount( &n ) != cudaSuccess ) return 0;
    return n;
#else
    return 0;
#endif
}

inline Info info( int index ) {
#ifndef USE_CPU
    cudaDeviceProp prop {};
    if ( cudaGetDeviceProperties( &prop, index ) != cudaSuccess )
        return { "Unknown", "" };
    char buf[128];
    std::snprintf( buf, sizeof( buf ), "%d SMs, %zu MiB VRAM",
                   prop.multiProcessorCount, prop.totalGlobalMem / ( 1024ull * 1024 ) );
    return { prop.name, buf };
#else
    (void)index;
    return { "CPU", "host execution" };
#endif
}

inline std::string name( int index ) {
    return info( index ).name;
}

inline std::string description( int index ) {
    return info( index ).description;
}

} // namespace PHOENIX::Compute::Device
