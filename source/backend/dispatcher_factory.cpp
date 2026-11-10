/**
 * @file dispatcher_factory.cpp
 * @brief The single place where a backend name becomes a concrete Dispatcher.
 */

#include "backend/dispatcher_factory.hpp"

#include <stdexcept>

#include "backend/backend.hpp"
#include "backend/dispatcher.hpp"
#include "misc/print.hpp"

#ifdef PHOENIX_BACKEND_CUDA
    #include "backend/cuda/cuda_availability.hpp"
    #include "backend/cuda/dispatcher_cuda.hpp"
#endif
#ifdef PHOENIX_BACKEND_VULKAN
    #include "backend/vulkan/dispatcher_vulkan.hpp"
#endif

namespace PHOENIX {

std::unique_ptr<Dispatcher> makeDispatcher( const std::string& backend, Solver& solver ) {
    const std::string name = backend.empty() ? BackendRegistry::defaultBackend().name : backend;

    if ( !BackendRegistry::isAvailable( name ) )
        throw std::runtime_error( "Unknown or unavailable compute backend '" + name +
                                  "'. Available: " + BackendRegistry::availableNames() );

#ifdef PHOENIX_BACKEND_CUDA
    if ( name == "cuda" ) {
        if ( !CUDA::runtimeAvailable() ) {
#ifdef PHOENIX_BACKEND_VULKAN
            if ( backend.empty() ) {
                PHOENIX::print::warn( "CUDA runtime not found; using the Vulkan backend." );
                return std::make_unique<DispatcherVulkan>( solver );
            }
#endif
            throw std::runtime_error(
                "The CUDA runtime could not be loaded. Install a CUDA toolkit (12.x) and put its 'bin' "
                "on PATH, or set PHOENIX_CUDA to the toolkit root"
#ifdef PHOENIX_BACKEND_VULKAN
                ", or select the Vulkan backend with --backend vulkan"
#endif
                "." );
        }
        return std::make_unique<DispatcherCUDA>( solver );
    }
#endif
#ifdef PHOENIX_BACKEND_VULKAN
    if ( name == "vulkan" ) return std::make_unique<DispatcherVulkan>( solver );
#endif

    throw std::runtime_error( "Compute backend '" + name +
                              "' is registered but has no dispatcher; the backend registry and "
                              "makeDispatcher() are out of sync." );
}

}
