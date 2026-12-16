/**
 * @file cuda_availability.cpp
 * @brief CUDA runtime discovery: which toolkit to load from, and whether it can be loaded.
 */

#include "backend/cuda/cuda_availability.hpp"

#include <cstdlib>
#include <filesystem>

#include "misc/print.hpp"

#if __has_include( "cuda_toolkit_path.hpp" )
    #include "cuda_toolkit_path.hpp"
#endif

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        /**
         * @brief Keeps <windows.h> from pulling in the rarely used API subset.
         */
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        /**
         * @brief Keeps <windows.h> from defining the min and max macros.
         */
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace PHOENIX::CUDA {

std::string toolkitRoot() {
    if ( const char* e = std::getenv( "PHOENIX_CUDA" ); e && *e ) return e;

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

const char* const kCudaRuntimeDlls[] = {
    PHOENIX_CUDA_DLL_CUFFT,
    PHOENIX_CUDA_DLL_NVRTC,
    PHOENIX_CUDA_DLL_DRIVER,
}; ///< The runtime DLLs whose presence decides availability. @note The names come from the linked CUDA targets, so they match the toolkit the binary was built against. cudart is linked statically, which leaves these plus the driver.

/**
 * @brief Loads one DLL from a specific directory.
 * @param[in] dir [const std::filesystem::path&] Directory containing the DLL.
 * @param[in] name [const char*] DLL file name.
  * @return [HMODULE] Handle of the loaded DLL, or null when it cannot be loaded.
 * @note LOAD_WITH_ALTERED_SEARCH_PATH so satellites such as nvrtc-builtins resolve from the same
 * directory as the DLL being loaded.
 */
HMODULE tryLoadFrom( const std::filesystem::path& dir, const char* name ) {
    const std::filesystem::path p = dir / name;
    return LoadLibraryExW( p.wstring().c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH );
}

/**
 * @brief Loads one CUDA DLL from the toolkit root, falling back to the normal search path.
 * @param[in] name [const char*] DLL file name.
  * @return [HMODULE] Handle of the first load that succeeds (toolkit bin/x64, toolkit bin, then the normal search path), or null when all fail.
 * @note CUDA 13+ keeps the redistributable DLLs in bin/x64, CUDA 12.x in bin.
 */
HMODULE loadCudaDll( const char* name ) {
    const std::string root = toolkitRoot();
    if ( !root.empty() ) {
        const std::filesystem::path base( root );
        if ( HMODULE m = tryLoadFrom( base / "bin" / "x64", name ) ) return m;
        if ( HMODULE m = tryLoadFrom( base / "bin", name ) ) return m;
    }
    return LoadLibraryA( name );
}

}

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

#else

bool runtimeAvailable() {
    return true;
}

#endif

}
