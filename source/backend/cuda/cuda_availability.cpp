// CUDA runtime discovery (include/backend/cuda/cuda_availability.hpp).
// Compiled only when PHOENIX_BACKEND_CUDA is on (see cmake/sources.cmake).

#include "backend/cuda/cuda_availability.hpp"

#include <cstdlib>
#include <filesystem>

#include "misc/print.hpp"

// Written by cmake/target_gpu.cmake with the toolkit the binary was built
// against. Optional so the file still compiles outside a configured build.
#if __has_include( "cuda_toolkit_path.hpp" )
    #include "cuda_toolkit_path.hpp"
#endif

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace PHOENIX::CUDA {

std::string toolkitRoot() {
    // Explicit override first: lets a user point the binary at another toolkit.
    if ( const char* e = std::getenv( "PHOENIX_CUDA" ); e && *e ) return e;

    // The toolkit this binary was built against, written by cmake/target_gpu.cmake.
    // Only used while it still exists, so a copied/moved release falls back to
    // the environment (or the normal DLL search) instead of a stale path.
#if defined(PHOENIX_CUDA_TOOLKIT_ROOT)
    {
        std::error_code ec;
        const std::filesystem::path root( PHOENIX_CUDA_TOOLKIT_ROOT );
        if ( std::filesystem::is_directory( root / "include", ec ) ) return root.string();
    }
#endif

#if defined(_WIN32)
    if ( const char* c = std::getenv( "CUDA_PATH" ); c && *c ) return c;
#else
    if ( const char* c = std::getenv( "CUDA_HOME" ); c && *c ) return c;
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

HMODULE tryLoadFrom( const std::filesystem::path& dir, const char* name ) {
    const std::filesystem::path p = dir / name;
    // LOAD_WITH_ALTERED_SEARCH_PATH so nvrtc-builtins etc. resolve from the
    // same directory as the DLL we load.
    return LoadLibraryExW( p.wstring().c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH );
}

HMODULE loadCudaDll( const char* name ) {
    const std::string root = toolkitRoot();
    if ( !root.empty() ) {
        const std::filesystem::path base( root );
        // CUDA 13+ keeps the redistributable DLLs in bin/x64; CUDA 12.x in bin.
        if ( HMODULE m = tryLoadFrom( base / "bin" / "x64", name ) ) return m;
        if ( HMODULE m = tryLoadFrom( base / "bin", name ) ) return m;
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
