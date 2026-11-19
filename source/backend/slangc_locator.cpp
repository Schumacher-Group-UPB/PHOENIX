/**
 * @file slangc_locator.cpp
 * @brief Finds slangc beside the executable, in PHOENIX_SLANGC, on PATH, or at the baked in-tree path.
 *
 * PHOENIX_SLANGC is a compile definition naming the in-tree slangc the build produced.
 */

#include "backend/detail/slangc_locator.hpp"

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        /**
         * @brief Trims the Windows headers to the core API.
         */
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        /**
         * @brief Stops the Windows headers from defining the min and max macros.
         */
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

#include <cstdlib>
#include <filesystem>
#include <system_error>
#include <vector>

#include "backend/detail/tool_locator.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Strips one pair of surrounding double quotes.
 * @param[in] s [std::string] The text to strip.
 * @return [std::string] The text without the surrounding quotes, or unchanged when it has none.
 */
std::string unquote( std::string s ) {
    if ( s.size() >= 2 && s.front() == '"' && s.back() == '"' ) s = s.substr( 1, s.size() - 2 );
    return s;
}

/**
 * @brief Directory of the running executable, or empty; the first place bundled assets are sought.
 * @return [std::string] The directory, or an empty string when the platform lookup fails.
 */
std::string executableDir() {
#if defined(_WIN32)
    wchar_t buf[4096];
    const DWORD n = GetModuleFileNameW( nullptr, buf, 4096 );
    if ( n == 0 || n >= 4096 ) return {};
    return std::filesystem::path( std::wstring( buf, n ) ).parent_path().string();
#else
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::read_symlink( "/proc/self/exe", ec );
    return ec ? std::string{} : p.parent_path().string();
#endif
}

}

std::string resolveSlangc( bool* bundled ) {
    if ( bundled ) *bundled = false;
#if defined(_WIN32)
    const char* const exe = "slangc.exe";
#else
    const char* const exe = "slangc";
#endif

    struct Candidate {
        std::string path;
        bool bundled;
    };
    std::vector<Candidate> candidates;
    const auto addDir = [&]( const std::string& d, bool is_bundled ) {
        if ( d.empty() ) return;
        candidates.push_back( { ( std::filesystem::path( d ) / exe ).string(), is_bundled } );
    };

    const std::string exe_dir = executableDir();
    addDir( exe_dir, true );
    addDir( ( std::filesystem::path( exe_dir ) / "bin" ).string(), true );

    if ( const char* env = std::getenv( "PHOENIX_SLANGC" ); env && *env ) {
        const std::string raw = unquote( env );
        std::error_code ec;
        if ( std::filesystem::is_directory( raw, ec ) )
            addDir( raw, false );
        else
            candidates.push_back( { raw, false } );
    }

    for ( const std::string& d : Tool::pathEntries() ) addDir( d, false );

    candidates.push_back( { unquote( PHOENIX_SLANGC ), false } );

    for ( const Candidate& c : candidates ) {
        if ( Tool::isRegularFile( c.path ) ) {
            if ( bundled ) *bundled = c.bundled;
            return c.path;
        }
    }
    return {};
}

}
