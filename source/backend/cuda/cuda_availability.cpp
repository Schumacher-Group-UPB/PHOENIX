// CUDA runtime discovery (include/backend/cuda/cuda_availability.hpp).
// Compiled only when PHOENIX_BACKEND_CUDA is on (see cmake/sources.cmake).

#include "backend/cuda/cuda_availability.hpp"

#include <cstdlib>

#include "misc/print.hpp"

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <filesystem>
#endif

namespace PHOENIX::CUDA {

std::string toolkitRoot() {
#if defined(_WIN32)
    if ( const char* e = std::getenv( "PHOENIX_CUDA" ); e && *e ) return e;
    if ( const char* c = std::getenv( "CUDA_PATH" ); c && *c ) return c;
#endif
    return {};
}

#if defined(_WIN32)

namespace {

// The DLL names below come from the linked CUDA::* targets (cmake/target_gpu.cmake),
// so they always match the toolkit this binary was built against.
// cudart is linked statically, so availability is decided by the toolkit DLLs
// that still need loading plus the driver.
const char* const kCudaRuntimeDlls[] = {
    PHOENIX_CUDA_DLL_CUFFT,
    PHOENIX_CUDA_DLL_NVRTC,
    PHOENIX_CUDA_DLL_DRIVER, // nvcuda.dll — present only with an NVIDIA driver
};

HMODULE loadCudaDll( const char* name ) {
    const std::string root = toolkitRoot();
    if ( !root.empty() ) {
        const std::filesystem::path p = std::filesystem::path( root ) / "bin" / name;
        // LOAD_WITH_ALTERED_SEARCH_PATH so nvrtc-builtins etc. resolve from the
        // same toolkit bin beside the DLL we load.
        if ( HMODULE m = LoadLibraryExW( p.wstring().c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH ) )
            return m;
    }
    return LoadLibraryA( name ); // normal search (PATH / app dir / system)
}

} // namespace

bool runtimeAvailable() {
    static const bool ok = [] {
        for ( const char* dll : kCudaRuntimeDlls ) {
            if ( !loadCudaDll( dll ) ) {
                PHOENIX::print::debug( std::string( "CUDA runtime not found: " ) + dll );
                return false;
            }
        }
        return true;
    }();
    return ok;
}

#else // !_WIN32

bool runtimeAvailable() {
    // The process could not have been started without libcudart/cufft/nvrtc, so
    // reaching this point means they are present.
    return true;
}

#endif

} // namespace PHOENIX::CUDA
