/**
 * @file phoenix_matrix_members.cpp
 * @brief Matrix and snapshot member I/O for the `.phoenix` project container, plus grid conversion.
 */

#include <cstdint>
#include <map>
#include <utility>

#include <nlohmann/json.hpp>

#include "system/detail/phoenix_project_internal.hpp"

namespace PHOENIX {

namespace detail {

Output::MatrixFormat manifestFormat( const std::string& name ) {
    Output::MatrixFormat fmt;
    if ( Output::parseFormatToken( name, fmt ) ) return fmt;
    return Output::MatrixFormat::Npy;
}

std::string matrixMemberName( const char* dir, const std::string& name, Output::MatrixFormat fmt ) {
    return std::string( dir ) + name + "." + Output::extensionFor( fmt );
}

bool readMatrixMember( const PhoenixArchive& archive, const std::string& member,
                       const std::string& name, Output::MatrixFormat fmt, PhoenixMatrix& m, std::string& err ) {
    std::vector<char> bytes;
    if ( !archive.readMember( member, bytes ) ) {
        err = archive.error();
        return false;
    }
    Output::MatrixData data;
    if ( !Output::parseMatrix( fmt, bytes, data, err ) ) return false;
    m.name       = name;
    m.rows       = data.rows;
    m.cols       = data.cols;
    m.is_complex = data.complex;
    if ( data.complex )
        m.complex_data = std::move( data.cdata );
    else
        m.real_data = std::move( data.rdata );
    return true;
}

std::string patchesMemberName( const char* dir, const std::string& name ) {
    return std::string( dir ) + name + ".patches.npz";
}

bool writePatchesMember( PhoenixArchive& archive, const std::string& member, const Output::PatchSet& set, std::string& err ) {
    const std::vector<char> bytes = Output::serializePatchesNpz( set );
    if ( bytes.empty() ) {
        err = "'" + member + "': the level cores do not fit one archive member";
        return false;
    }
    if ( !archive.writeMember( member, bytes.data(), bytes.size() ) ) {
        err = archive.error();
        return false;
    }
    return true;
}

bool readPatchesMember( const PhoenixArchive& archive, const std::string& member, const std::string& name, PhoenixPatches& patches, std::string& err ) {
    std::vector<char> bytes;
    if ( !archive.readMember( member, bytes ) ) {
        err = archive.error();
        return false;
    }
    patches.name = name;
    if ( !Output::parsePatchesNpz( bytes, patches.set, err ) ) {
        err = "'" + member + "': " + err;
        return false;
    }
    return true;
}

bool readSnapshot( const PhoenixArchive& archive, const std::string& id,
                   Output::MatrixFormat fmt, PhoenixSnapshot& snap, std::string& err ) {
    std::string js;
    if ( !archive.readMemberString( kSnapshotsDir + id + ".json", js ) ) {
        err = archive.error();
        return false;
    }
    try {
        auto j = nlohmann::json::parse( js );
        snap.id    = id;
        snap.label = j.value( "label", std::string() );
        snap.time  = j.value( "time", 0.0 );
        snap.N_c   = j.value( "N_c", static_cast<std::uint32_t>( 0 ) );
        snap.N_r   = j.value( "N_r", static_cast<std::uint32_t>( 0 ) );
        snap.zones = j.value( "zones", std::string() );
        if ( j.contains( "params" ) ) snap.params_json = j["params"].dump();
        if ( j.contains( "envelopes" ) )
            snap.envelopes = j["envelopes"].get<std::map<std::string, std::string>>();
        if ( j.contains( "matrices" ) && j["matrices"].is_array() ) {
            for ( const auto& nm : j["matrices"] ) {
                const std::string name = nm.get<std::string>();
                PhoenixMatrix   m;
                if ( !readMatrixMember( archive, matrixMemberName( kSnapshotsDir, id + "_" + name, fmt ),
                                        name, fmt, m, err ) )
                    return false;
                snap.matrices.push_back( std::move( m ) );
            }
        }
        if ( j.contains( "patches" ) && j["patches"].is_array() ) {
            for ( const auto& nm : j["patches"] ) {
                const std::string name = nm.get<std::string>();
                PhoenixPatches    p;
                if ( !readPatchesMember( archive, patchesMemberName( kSnapshotsDir, id + "_" + name ), name, p, err ) ) return false;
                snap.patches.push_back( std::move( p ) );
            }
        }
    } catch ( const nlohmann::json::exception& ex ) {
        err = "snapshot '" + id + "': " + ex.what();
        return false;
    }
    return true;
}

std::vector<char> serializeMatrixMember( const PhoenixMatrix& m, Output::MatrixFormat fmt ) {
    Output::MatrixData data;
    data.complex = m.is_complex;
    data.rows    = m.rows;
    data.cols    = m.cols;
    if ( m.is_complex )
        data.cdata = m.complex_data;
    else
        data.rdata = m.real_data;
    return Output::serializeMatrix( fmt, data, -1, {} );
}

std::vector<std::string> matrixNamesInDir( const PhoenixArchive& archive, const std::string& dir ) {
    static const char*       kExts[] = { "npy", "ash", "txt" };
    std::vector<std::string> names;
    for ( const auto& member : archive.listMembers() ) {
        if ( member.rfind( dir, 0 ) != 0 ) continue;
        for ( const char* ext : kExts ) {
            const std::string suffix = std::string( "." ) + ext;
            if ( member.size() <= dir.size() + suffix.size() ) continue;
            if ( member.compare( member.size() - suffix.size(), suffix.size(), suffix ) != 0 ) continue;
            names.push_back( member.substr( dir.size(), member.size() - dir.size() - suffix.size() ) );
            break;
        }
    }
    return names;
}

}

namespace {

using namespace detail;

/**
 * @brief Resamples a matrix onto a different grid by nearest-neighbour lookup.
 * @param[in] src [const PhoenixMatrix&] Matrix to resample.
 * @param[in] rows [std::size_t] Target row count.
 * @param[in] cols [std::size_t] Target column count.
 * @return [PhoenixMatrix] A copy of @p src with the target shape and nearest-neighbour data.
 */
PhoenixMatrix resizeMatrix( const PhoenixMatrix& src, std::size_t rows, std::size_t cols ) {
    PhoenixMatrix out = src;
    out.rows = rows;
    out.cols = cols;
    const std::size_t sr = src.rows ? src.rows : 1;
    const std::size_t sc = src.cols ? src.cols : 1;

    auto nearest_src_r = [&]( std::size_t r ) { std::size_t v = ( r * sr ) / rows; return v < sr ? v : sr - 1; };
    auto nearest_src_c = [&]( std::size_t c ) { std::size_t v = ( c * sc ) / cols; return v < sc ? v : sc - 1; };

    if ( src.is_complex ) {
        out.complex_data.resize( rows * cols );
        for ( std::size_t r = 0; r < rows; r++ ) {
            const std::size_t srow = nearest_src_r( r );
            for ( std::size_t c = 0; c < cols; c++ )
                out.complex_data[r * cols + c] = src.complex_data[srow * src.cols + nearest_src_c( c )];
        }
    } else {
        out.real_data.resize( rows * cols );
        for ( std::size_t r = 0; r < rows; r++ ) {
            const std::size_t srow = nearest_src_r( r );
            for ( std::size_t c = 0; c < cols; c++ )
                out.real_data[r * cols + c] = src.real_data[srow * src.cols + nearest_src_c( c )];
        }
    }
    return out;
}

}

bool PhoenixProject::convertMatrices( PhoenixLoadData& out, const std::string& want_precision,
                                      const std::vector<int>& want_N, std::string& err ) {
    ( void )want_precision;
    if ( want_N.size() < 2 ) {
        err = "convert-on-mismatch: target grid must be {N_c, N_r}";
        return false;
    }
    const std::size_t target_nc = static_cast<std::size_t>( want_N[0] );
    const std::size_t target_nr = static_cast<std::size_t>( want_N[1] );
    for ( auto& m : out.matrices ) {
        if ( m.rows == target_nr && m.cols == target_nc ) continue;
        if ( m.rows == 0 || m.cols == 0 ) {
            err = "convert-on-mismatch: matrix '" + m.name + "' is empty or malformed";
            return false;
        }
        m = resizeMatrix( m, target_nr, target_nc );
    }
    return true;
}

}
