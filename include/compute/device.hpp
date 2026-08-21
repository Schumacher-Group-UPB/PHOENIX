#pragma once

#include <cstdio>
#include <string>
#include <cuda_runtime.h>

// Backend-neutral device enumeration. This is the backend-abstraction seam: the
// GUI and any consumer ask the backend how many compute devices exist and what
// they are, without including CUDA headers directly. CUDA is implemented here;
// other backends (Vulkan, ...) slot in later.
namespace PHOENIX::Compute::Device {

struct Info {
    std::string name;        // e.g. "NVIDIA GeForce RTX 3070"
    std::string description; // e.g. "46 SMs, 8192 MiB VRAM"
};

// Number of usable compute devices.
inline int count() {
    int n = 0;
    if ( cudaGetDeviceCount( &n ) != cudaSuccess ) return 0;
    return n;
}

inline Info info( int index ) {
    cudaDeviceProp prop {};
    if ( cudaGetDeviceProperties( &prop, index ) != cudaSuccess )
        return { "Unknown", "" };
    char buf[128];
    std::snprintf( buf, sizeof( buf ), "%d SMs, %zu MiB VRAM",
                   prop.multiProcessorCount, prop.totalGlobalMem / ( 1024ull * 1024 ) );
    return { prop.name, buf };
}

inline std::string name( int index ) {
    return info( index ).name;
}

inline std::string description( int index ) {
    return info( index ).description;
}

} // namespace PHOENIX::Compute::Device
