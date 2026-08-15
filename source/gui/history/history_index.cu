#ifdef SFML_RENDER

#include "gui/history/history_index.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <utility>
#include "system/filehandler.hpp"

namespace PHOENIX::Gui {

namespace {
// Parse the first line of a PHOENIX .txt matrix file:
//   # SIZE <Nc> <Nr> LX <Lx> LY <Ly> DX <dx> DY <dy> TIME <t> [OSC ...] :: PHOENIX_ MATRIX
bool parseHeaderLine( const std::string& line, HistoryFrame& out ) {
    std::istringstream iss( line );
    std::vector<std::string> tok;
    std::string word;
    while ( iss >> word ) tok.push_back( word );
    if ( tok.size() < 9 || tok[0] != "#" || tok[1] != "SIZE" ) return false;
    out.Nc = std::atoi( tok[2].c_str() );
    out.Nr = std::atoi( tok[3].c_str() );
    for ( size_t i = 4; i + 1 < tok.size(); ++i ) {
        if      ( tok[i] == "LX" )   out.Lx = std::atof( tok[i + 1].c_str() );
        else if ( tok[i] == "LY" )   out.Ly = std::atof( tok[i + 1].c_str() );
        else if ( tok[i] == "DX" )   out.dx = std::atof( tok[i + 1].c_str() );
        else if ( tok[i] == "DY" )   out.dy = std::atof( tok[i + 1].c_str() );
        else if ( tok[i] == "TIME" ) out.t  = std::atof( tok[i + 1].c_str() );
    }
    return out.Nc > 0 && out.Nr > 0;
}
} // namespace

int HistoryIndex::scan( const std::string& dir ) {
    frames_.clear();
    key_offsets_.clear();

    std::error_code ec;
    for ( std::filesystem::directory_iterator it( dir, ec ), end;
          !ec && it != end; it.increment( ec ) ) {
        const auto& p = it->path();
        if ( !it->is_regular_file( ec ) || p.extension() != ".txt" ) continue;

        std::ifstream f( p );
        if ( !f.is_open() ) continue;
        std::string line;
        if ( !std::getline( f, line ) ) continue;

        HistoryFrame fr;
        fr.path = p.string();
        if ( !parseHeaderLine( line, fr ) ) continue;

        // Key from the filename: "<key>_<time>", where <time> is a number.
        // Keys themselves may contain underscores, so split at the LAST '_'.
        const std::string stem = p.stem().string();
        const size_t us = stem.rfind( '_' );
        if ( us == std::string::npos ) continue;
        char* endp = nullptr;
        std::strtod( stem.c_str() + us + 1, &endp );
        if ( endp == stem.c_str() + us + 1 || *endp != '\0' ) continue; // not a time suffix
        fr.key = stem.substr( 0, us );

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
    out.resize( (size_t)f.Nc * f.Nr );
    return fh.loadMatrixFromFile( f.path, out.data() );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
