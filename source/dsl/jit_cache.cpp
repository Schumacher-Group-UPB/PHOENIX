/**
 * @file jit_cache.cpp
 * @brief Disk cache of compiled artifacts and small text blobs.
 */

#include "dsl/jit_cache.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

namespace PHOENIX::DSL {

namespace {

/**
 * @brief The cache directory: `PHOENIX_CACHE_DIR`, else `~/.cache/phoenix`.
 * Falls back from HOME to USERPROFILE and finally to the system temp directory, so a
 * host with no home variable still gets a writable path.
 * @return [std::string] Directory path, not created here.
 */
std::string defaultCacheDir() {
    if ( const char* e = std::getenv( "PHOENIX_CACHE_DIR" ); e && *e ) return e;
    std::string home;
    if ( const char* h = std::getenv( "HOME" ); h && *h ) home = h;
    else if ( const char* h = std::getenv( "USERPROFILE" ); h && *h ) home = h;
    else home = std::filesystem::temp_directory_path().string();
    return ( std::filesystem::path( home ) / ".cache" / "phoenix" ).string();
}

}

JitCache::JitCache() : JitCache( defaultCacheDir() ) {}

JitCache::JitCache( std::string dir ) : dir_( std::move( dir ) ) {}

std::string JitCache::keyFor( const std::string& source, const std::string& toolchain_tag ) {
    return hex64( fnv1a64( source + "|" + toolchain_tag ) );
}

bool JitCache::load( const std::string& key, std::string& out_ptx ) const {
    if ( bypass_load_ ) return false;
    return loadFile( key, out_ptx, ".ptx" );
}

void JitCache::store( const std::string& key, const std::string& ptx ) {
    storeFile( key, ptx, ".ptx" );
}

bool JitCache::loadText( const std::string& key, std::string& out ) const {
    return loadFile( key, out, ".tune" );
}

void JitCache::storeText( const std::string& key, const std::string& text ) {
    storeFile( key, text, ".tune" );
}

bool JitCache::loadFile( const std::string& key, std::string& out, const char* ext ) const {
    std::lock_guard<std::mutex> lk( mutex_ );
    std::ifstream f( std::filesystem::path( dir_ ) / ( key + ext ), std::ios::binary );
    if ( !f ) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    if ( ss.str().empty() ) return false;
    out = ss.str();
    return true;
}

void JitCache::storeFile( const std::string& key, const std::string& content, const char* ext ) {
    std::lock_guard<std::mutex> lk( mutex_ );
    std::error_code ec;
    std::filesystem::create_directories( dir_, ec );
    if ( ec ) return;
    const auto tmp = std::filesystem::path( dir_ ) / ( key + ext + ".tmp" );
    const auto dst = std::filesystem::path( dir_ ) / ( key + ext );
    {
        std::ofstream f( tmp, std::ios::binary | std::ios::trunc );
        if ( !f ) return;
        f << content;
    }
    std::filesystem::rename( tmp, dst, ec );
    (void)ec;
}

}
