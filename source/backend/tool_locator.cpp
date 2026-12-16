/**
 * @file tool_locator.cpp
 * @brief Locates and runs the external tools the JIT back ends depend on.
 */

#include "backend/detail/tool_locator.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>

namespace PHOENIX::Tool {

namespace {

#if defined( _WIN32 )
constexpr const char* kExeSuffix = ".exe"; ///< Executable suffix of the host platform.
constexpr char kPathSeparator = ';';       ///< Separator between PATH entries.
#else
constexpr const char* kExeSuffix = "";     ///< Executable suffix of the host platform.
constexpr char kPathSeparator = ':';       ///< Separator between PATH entries.
#endif

}

bool isRegularFile( const std::string& path ) {
    if ( path.empty() ) return false;
    std::error_code ec;
    return std::filesystem::is_regular_file( path, ec );
}

std::vector<std::string> pathEntries() {
    std::vector<std::string> out;
    const char* path = std::getenv( "PATH" );
    if ( !path || !*path ) return out;
    const std::string p( path );
    std::size_t start = 0;
    for ( ;; ) {
        const std::size_t end = p.find( kPathSeparator, start );
        out.push_back( p.substr( start, end == std::string::npos ? std::string::npos : end - start ) );
        if ( end == std::string::npos ) break;
        start = end + 1;
    }
    return out;
}

std::string findExecutable( const std::string& name, const std::vector<std::string>& dirs ) {
    const std::string exe = name + kExeSuffix;
    std::vector<std::string> search = dirs;
    for ( std::string& d : pathEntries() ) search.push_back( std::move( d ) );
    for ( const std::string& d : search ) {
        if ( d.empty() ) continue;
        const std::string candidate = ( std::filesystem::path( d ) / exe ).string();
        if ( isRegularFile( candidate ) ) return candidate;
    }
    return {};
}

std::string readTextFile( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    if ( !f ) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string runToolToText( const std::string& command, const std::string& output_path ) {
    std::string line;
#if defined( _WIN32 )
    line = "call ";
#endif
    line += command;
    if ( std::system( line.c_str() ) != 0 ) return {};
    return readTextFile( output_path );
}

}
