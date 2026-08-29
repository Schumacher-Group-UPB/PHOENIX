// Dispatcher factory (include/backend/dispatcher_factory.hpp).
//
// Host-compiled: it names the concrete backend dispatchers through their
// headers, each under its own PHOENIX_BACKEND_* guard (DispatcherCUDA's header
// is CUDA-only, so the include is `#ifdef`-protected and a Vulkan-only build
// compiles without the CUDA toolkit). The selection logic itself is trivial —
// the point of the file is that there is exactly ONE place where a backend name
// becomes an object.

#include "backend/dispatcher_factory.hpp"

#include <stdexcept>

#include "backend/backend.hpp"
#include "backend/dispatcher.hpp"

#ifdef PHOENIX_BACKEND_CUDA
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
    if ( name == "cuda" ) return std::make_unique<DispatcherCUDA>( solver );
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
