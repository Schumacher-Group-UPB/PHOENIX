// Dispatcher factory (include/backend/dispatcher_factory.hpp).
// Host-compiled; each concrete dispatcher header is included under its own
// PHOENIX_BACKEND_* guard so a Vulkan-only build needs no CUDA toolkit. The
// point of the file is that there is exactly ONE place where a backend name
// becomes an object.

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

    // Validate against the registry first, so an unknown name and a
    // known-but-not-compiled-in name produce the same clear message.
    if ( !BackendRegistry::isAvailable( name ) )
        throw std::runtime_error( "Unknown or unavailable compute backend '" + name +
                                  "'. Available: " + BackendRegistry::availableNames() );

#ifdef PHOENIX_BACKEND_CUDA
    if ( name == "cuda" ) {
        // A missing CUDA runtime must be a clean error (or a Vulkan fallback for
        // the multi-backend build), never a load-time crash: the CUDA imports are
        // delay-loaded on Windows and this is the gate before any CUDA call.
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

    // Registry and factory disagree — a backend was added to one list only.
    throw std::runtime_error( "Compute backend '" + name +
                              "' is registered but has no dispatcher; the backend registry and "
                              "makeDispatcher() are out of sync." );
}

} // namespace PHOENIX
