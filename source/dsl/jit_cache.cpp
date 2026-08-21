// JitCache implementation (include/dsl/jit_cache.hpp).

#include "dsl/jit_cache.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

namespace PHOENIX::DSL {

namespace {

// ~/.cache/phoenix/ on POSIX, %USERPROFILE%\.cache\phoenix on Windows, the
// system temp dir as a last resort. PHOENIX_CACHE_DIR overrides outright.
std::string defaultCacheDir() {
    if ( const char* e = std::getenv( "PHOENIX_CACHE_DIR" ); e && *e ) return e;
    std::string home;
    if ( const char* h = std::getenv( "HOME" ); h && *h ) home = h;
    else if ( const char* h = std::getenv( "USERPROFILE" ); h && *h ) home = h;
    else home = std::filesystem::temp_directory_path().string();
    return ( std::filesystem::path( home ) / ".cache" / "phoenix" ).string();
}

} // namespace

JitCache::JitCache() : JitCache( defaultCacheDir() ) {}

JitCache::JitCache( std::string dir ) : dir_( std::move( dir ) ) {}

std::string JitCache::keyFor( const std::string& source, const std::string& toolchain_tag ) {
    return hex64( fnv1a64( source + "|" + toolchain_tag ) );
}

bool JitCache::load( const std::string& key, std::string& out_ptx ) const {
    if ( bypass_load_ ) return false; // --jit alwaysrecompile: always compile from source
    std::lock_guard<std::mutex> lk( mutex_ );
    std::ifstream f( std::filesystem::path( dir_ ) / ( key + ".ptx" ), std::ios::binary );
    if ( !f ) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    if ( ss.str().empty() ) return false; // corrupt entry == miss
    out_ptx = ss.str();
    return true;
}

void JitCache::store( const std::string& key, const std::string& ptx ) {
    std::lock_guard<std::mutex> lk( mutex_ );
    std::error_code ec;
    std::filesystem::create_directories( dir_, ec );
    if ( ec ) return;
    const auto tmp = std::filesystem::path( dir_ ) / ( key + ".ptx.tmp" );
    const auto dst = std::filesystem::path( dir_ ) / ( key + ".ptx" );
    {
        std::ofstream f( tmp, std::ios::binary | std::ios::trunc );
        if ( !f ) return;
        f << ptx;
    }
    std::filesystem::rename( tmp, dst, ec ); // atomic on the same volume
    (void)ec;
}

} // namespace PHOENIX::DSL
