/**
 * @file history_index.cpp
 * @brief Header-only scanning of history files, plus the lazy and asynchronous frame loads.
 */

#ifdef SFML_RENDER

#include "gui/history/history_index.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include "misc/matrix_io.hpp"
#include "system/filehandler.hpp"
#include "misc/string_util.hpp"

namespace PHOENIX::Gui {

namespace {
constexpr size_t kMaxFrameElements = 8192ull * 8192ull; ///< Upper bound on a frame's element count. Guards a crafted or corrupt header that would otherwise force a multi-GB allocation; grids beyond roughly 8192² are not a supported use case.

/**
 * @brief Parses the `# SIZE <Nc> <Nr> LX … TIME <t> :: PHOENIX_MATRIX` header line.
 * Integers go through from_chars rather than atoi, so garbage such as
 * "SIZE 12abc 4" is rejected instead of silently truncated, and both the
 * dimensions and the resulting element count are capped.
 * @param[in] line [const std::string&] One matrix-file header line.
 * @param[in,out] out [HistoryFrame&] Receives the grid size, physical extents and time parsed from the line.
 * @return [bool] false when the line is not a usable header.
 */
bool parseHeaderLine( const std::string& line, HistoryFrame& out ) {
    std::istringstream iss( line );
    std::vector<std::string> tok;
    std::string word;
    while ( iss >> word ) tok.push_back( word );
    if ( tok.size() < 9 || tok[0] != "#" || tok[1] != "SIZE" ) return false;

    const auto parseInt = []( const std::string& s, int& out ) {
        int v = 0;
        const auto res = std::from_chars( s.data(), s.data() + s.size(), v );
        if ( res.ec != std::errc() || res.ptr != s.data() + s.size() ) return false;
        if ( v <= 0 || (size_t)v > 8192 ) return false;
        out = v;
        return true;
    };
    if ( !parseInt( tok[2], out.Nc ) || !parseInt( tok[3], out.Nr ) ) return false;
    if ( (size_t)out.Nc * (size_t)out.Nr > kMaxFrameElements ) return false;

    for ( size_t i = 4; i + 1 < tok.size(); ++i ) {
        const double v = std::strtod( tok[i + 1].c_str(), nullptr );
        if ( !std::isfinite( v ) ) return false;
        if      ( tok[i] == "LX" )   out.Lx = v;
        else if ( tok[i] == "LY" )   out.Ly = v;
        else if ( tok[i] == "DX" )   out.dx = v;
        else if ( tok[i] == "DY" )   out.dy = v;
        else if ( tok[i] == "TIME" ) out.t  = v;
    }
    return true;
}
}

int HistoryIndex::scan( const std::string& dir, double Lx, double Ly, double dx, double dy ) {
    frames_.clear();
    key_offsets_.clear();

    std::error_code ec;
    for ( std::filesystem::directory_iterator it( dir, ec ), end;
          !ec && it != end; it.increment( ec ) ) {
        const auto& p = it->path();
        if ( !it->is_regular_file( ec ) ) continue;

        const std::string ext = PHOENIX::Str::toLower( p.extension().string() );
        if ( ext != ".txt" && ext != ".npy" && ext != ".ash" ) continue;

        HistoryFrame fr;
        fr.path = p.string();
        PHOENIX::Output::MatrixProbe probe;
        std::string                  error;
        if ( !PHOENIX::Output::probeMatrixFile( fr.path, probe, error ) ) continue;
        fr.Nc = (int)probe.cols;
        fr.Nr = (int)probe.rows;
        if ( fr.Nc <= 0 || fr.Nr <= 0 ) continue;
        if ( (size_t)fr.Nc * (size_t)fr.Nr > kMaxFrameElements ) continue;

        if ( ext == ".txt" ) {
            std::ifstream f( p );
            if ( f.is_open() ) {
                std::string line;
                if ( std::getline( f, line ) ) parseHeaderLine( line, fr );
            }
        }
        if ( fr.Lx == 0 && fr.dx == 0 ) {
            fr.Lx = Lx;
            fr.Ly = Ly;
            fr.dx = dx;
            fr.dy = dy;
        }

        const std::string stem = p.stem().string();
        const size_t us = stem.rfind( '_' );
        if ( us == std::string::npos ) continue;
        char* endp = nullptr;
        const double t_suffix = std::strtod( stem.c_str() + us + 1, &endp );
        if ( endp == stem.c_str() + us + 1 || *endp != '\0' ) continue;
        fr.key = stem.substr( 0, us );
        if ( ext != ".txt" ) fr.t = t_suffix;

        frames_.push_back( std::move( fr ) );
    }

    std::sort( frames_.begin(), frames_.end(), []( const HistoryFrame& a, const HistoryFrame& b ) {
        if ( a.key != b.key ) return a.key < b.key;
        return a.t < b.t;
    } );
    for ( size_t i = 0; i < frames_.size(); ++i )
        if ( key_offsets_.find( frames_[i].key ) == key_offsets_.end() )
            key_offsets_[frames_[i].key] = i;

    return (int)frames_.size();
}

std::vector<std::string> HistoryIndex::keys() const {
    std::vector<std::string> out;
    for ( const auto& [k, off] : key_offsets_ ) out.push_back( k );
    return out;
}

int HistoryIndex::frameCount( const std::string& key ) const {
    const auto it = key_offsets_.find( key );
    if ( it == key_offsets_.end() ) return 0;
    const size_t begin = it->second;
    const size_t end   = ( std::next( it ) != key_offsets_.end() ) ? std::next( it )->second : frames_.size();
    return (int)( end - begin );
}

const HistoryFrame* HistoryIndex::frameAt( const std::string& key, int index ) const {
    const auto it = key_offsets_.find( key );
    if ( it == key_offsets_.end() ) return nullptr;
    const size_t begin = it->second;
    const size_t end   = ( std::next( it ) != key_offsets_.end() ) ? std::next( it )->second : frames_.size();
    if ( index < 0 || (size_t)index >= end - begin ) return nullptr;
    return &frames_[begin + (size_t)index];
}

bool HistoryIndex::loadFrame( const FileHandler& fh, const HistoryFrame& f, std::vector<Type::complex>& out ) const {
    const size_t n = (size_t)f.Nc * (size_t)f.Nr;
    if ( n == 0 || n > kMaxFrameElements ) return false;
    out.resize( n );
    return fh.loadMatrixFromFile( f.path, out.data() );
}

namespace {
/**
 * @brief Returns a ready future carrying a failed load result.
 * Lets requestFrame() report a guard failure without making the caller branch on
 * a different return type; the promise is fulfilled before the future is used.
 * @return [std::shared_future<std::shared_ptr<const FileHandler::LoadResult>>] Future that is already ready and holds an empty LoadResult.
 */
std::shared_future<std::shared_ptr<const FileHandler::LoadResult>> failedLoad() {
    std::promise<std::shared_ptr<const FileHandler::LoadResult>> p;
    auto future = p.get_future().share();
    p.set_value( std::make_shared<FileHandler::LoadResult>() );
    return future;
}
}

std::shared_future<std::shared_ptr<const FileHandler::LoadResult>>
HistoryIndex::requestFrame( const FileHandler& fh, const HistoryFrame& f ) const {
    const size_t n = (size_t)f.Nc * (size_t)f.Nr;
    if ( n == 0 || n > kMaxFrameElements ) return failedLoad();
    return fh.requestMatrixLoad( f.path, n );
}

void HistoryIndex::prefetchFrames( const FileHandler& fh, const std::vector<const HistoryFrame*>& fs ) const {
    if ( fs.empty() ) return;
    const HistoryFrame* first = fs.front();
    if ( !first ) return;
    const size_t n = (size_t)first->Nc * (size_t)first->Nr;
    if ( n == 0 || n > kMaxFrameElements ) return;
    std::vector<std::string> paths;
    paths.reserve( fs.size() );
    for ( const auto* f : fs )
        if ( f ) paths.push_back( f->path );
    fh.prefetchMatrices( paths, n );
}

}

#endif
