/**
 * @file device.cpp
 * @brief Backend dispatch for the Compute::Device queries.
 *
 * Kept structurally parallel to dispatcher_factory.cpp so the two cannot disagree about which
 * backends exist; an unknown or uncompiled backend answers "no devices" instead of failing.
 */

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

void bindCurrentThread( const std::string& backend, int hint_index ) {
#ifdef PHOENIX_BACKEND_CUDA
    if ( backend == "cuda" ) { Backends::cudaBindCurrentThread( hint_index ); return; }
#endif
#ifdef PHOENIX_BACKEND_VULKAN
    if ( backend == "vulkan" ) { Backends::vulkanBindCurrentThread( hint_index ); return; }
#endif
    (void)backend;
    (void)hint_index;
}

}
