// Backend dispatch for the Compute::Device queries (include/compute/device.hpp).
//
// Deliberately trivial: the interesting code is per-backend, and this file's only
// job is to route by name. It mirrors makeDispatcher()'s structure — same macros,
// same "unknown name is not fatal" policy — so the two cannot disagree about
// which backends exist.

#include "compute/device.hpp"
#include "compute/device_backends.hpp"

namespace PHOENIX::Compute::Device {

int count( const std::string& backend ) {
#ifdef PHOENIX_BACKEND_CUDA
    if ( backend == "cuda" ) return Backends::cudaCount();
#endif
#ifdef PHOENIX_BACKEND_VULKAN
    if ( backend == "vulkan" ) return Backends::vulkanCount();
#endif
    (void)backend;
    return 0;
}

Info info( const std::string& backend, int index ) {
#ifdef PHOENIX_BACKEND_CUDA
    if ( backend == "cuda" ) return Backends::cudaInfo( index );
#endif
#ifdef PHOENIX_BACKEND_VULKAN
    if ( backend == "vulkan" ) return Backends::vulkanInfo( index );
#endif
    (void)index;
    // Named rather than empty: this string reaches the run summary's
    // "Device Used:" line, where a blank would read as a formatting bug.
    return { "Unknown device", "backend '" + backend + "' reports no devices", {} };
}

int selected( const std::string& backend, int hint_index ) {
#ifdef PHOENIX_BACKEND_CUDA
    if ( backend == "cuda" ) return Backends::cudaSelected( hint_index );
#endif
#ifdef PHOENIX_BACKEND_VULKAN
    if ( backend == "vulkan" ) return Backends::vulkanSelected( hint_index );
#endif
    (void)backend;
    (void)hint_index;
    return -1;
}

void select( const std::string& backend, int hint_index ) {
#ifdef PHOENIX_BACKEND_CUDA
    if ( backend == "cuda" ) { Backends::cudaSelect( hint_index ); return; }
#endif
#ifdef PHOENIX_BACKEND_VULKAN
    if ( backend == "vulkan" ) { Backends::vulkanSelect( hint_index ); return; }
#endif
    (void)backend;
    (void)hint_index;
}

} // namespace PHOENIX::Compute::Device
