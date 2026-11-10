/**
 * @file phoenix_project.cpp
 * @brief Zip archive reader/writer behind the `.phoenix` project container.
 */

#include "system/phoenix_project.hpp"

#include "dsl/hash.hpp"
#include "misc/matrix_io.hpp"

#include <nlohmann/json.hpp>
#include "miniz_zip.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>
#include <utility>

#ifndef PHOENIX_VERSION
    /**
     * @brief TODO
     */
    #define PHOENIX_VERSION "unknown"
#endif
#ifndef GIT_COMMIT
    /**
     * @brief TODO
     */
    #define GIT_COMMIT "unknown"
#endif

namespace PHOENIX {

namespace {
constexpr int            kSchemaVersion   = 2; ///< Manifest schema written here; a newer file is refused.
constexpr const char*    kManifest        = "manifest.json"; ///< TODO
constexpr const char*    kConfig          = "config.runstring"; ///< TODO
constexpr const char*    kState           = "state.json"; ///< TODO
constexpr const char*    kProvenance      = "provenance.json"; ///< TODO
constexpr const char*    kTimeline        = "timeline.json"; ///< TODO
constexpr const char*    kLayout          = "layout.ini"; ///< TODO
constexpr const char*    kPanels          = "panels.json"; ///< TODO
constexpr const char*    kSystemDef       = "system.definition"; ///< TODO
constexpr const char*    kMatricesDir     = "matrices/"; ///< TODO
constexpr const char*    kSnapshotsDir    = "snapshots/"; ///< TODO

/**
 * @brief Manifest token naming a save profile.
 * @param[in] p [PhoenixProfile] TODO
 * @return [std::string] TODO
 */
std::string profileToString( PhoenixProfile p ) {
    switch ( p ) {
        case PhoenixProfile::ConfigOnly: return "config-only";
        case PhoenixProfile::ConfigState: return "config+state";
        case PhoenixProfile::Full: return "full";
    }
    return "config+state";
}

/**
 * @brief Local-time ISO-8601 timestamp recorded as the creation time.
 * @return [std::string] TODO
 */
std::string nowStringIso() {
    const auto now = std::chrono::system_clock::now();
    const auto tt  = std::chrono::system_clock::to_time_t( now );
    char       buf[32];
    struct tm  tmv;
#if defined( _WIN32 )
    localtime_s( &tmv, &tt );
#else
    localtime_r( &tt, &tmv );
#endif
    std::strftime( buf, sizeof( buf ), "%Y-%m-%dT%H:%M:%SZ", &tmv );
    return buf;
}

/**
 * @brief Minimal RAII wrapper over the miniz zip API.
 *
 * The reader/writer below only ever sees named members, never zip internals.
 */
class PhoenixArchive {
   public:
    /**
     * @brief TODO
     */
    PhoenixArchive() = default;
    /**
     * @brief TODO
     */
    ~PhoenixArchive() { close(); }
    /**
     * @brief TODO
     */
    PhoenixArchive( const PhoenixArchive& )            = delete;
    /**
     * @brief TODO
     * @return [PhoenixArchive&] TODO
     */
    PhoenixArchive& operator=( const PhoenixArchive& ) = delete;

    /**
     * @brief TODO
     * @param[in] path [const std::string&] TODO
     * @return [bool] TODO
     */
    bool openRead( const std::string& path ) {
        std::memset( &zip_, 0, sizeof( zip_ ) );
        if ( !mz_zip_reader_init_file( &zip_, path.c_str(), 0 ) ) {
            error_ = "unable to open '" + path + "' as a .phoenix (zip) archive";
            return false;
        }
        mode_ = Mode::Read;
        open_ = true;
        return true;
    }

    /**
     * @brief TODO
     * @param[in] path [const std::string&] TODO
     * @return [bool] TODO
     */
    bool openWrite( const std::string& path ) {
        std::memset( &zip_, 0, sizeof( zip_ ) );
        if ( !mz_zip_writer_init_file( &zip_, path.c_str(), 0 ) ) {
            error_ = "unable to create '" + path + "'";
            return false;
        }
        mode_ = Mode::Write;
        open_ = true;
        return true;
    }

    /**
     * @brief Adds one named member to the archive.
     * Every member is deflated: matrix payloads are the bulk of the archive and
     * the small text members cost nothing to compress.
     * @param[in] name [const std::string&] TODO
     * @param[in] data [const void*] TODO
     * @param[in] size [size_t] TODO
     * @return [bool] TODO
     */
    bool writeMember( const std::string& name, const void* data, size_t size ) {
        if ( mode_ != Mode::Write || !open_ ) {
            error_ = "archive not open for writing";
            return false;
        }
        const int level = MZ_DEFAULT_LEVEL;
        if ( !mz_zip_writer_add_mem( &zip_, name.c_str(), data, size, level ) ) {
            error_ = "failed to write member '" + name + "'";
            return false;
        }
        return true;
    }

    /**
     * @brief TODO
     * @param[in] name [const std::string&] TODO
     * @param[in] contents [const std::string&] TODO
     * @return [bool] TODO
     */
    bool writeMemberString( const std::string& name, const std::string& contents ) {
        return writeMember( name, contents.data(), contents.size() );
    }

    /**
     * @brief TODO
     * @param[in] name [const std::string&] TODO
     * @param[in,out] out [std::vector<char>&] TODO
     * @return [bool] TODO
     */
    bool readMember( const std::string& name, std::vector<char>& out ) const {
        if ( mode_ != Mode::Read || !open_ ) {
            error_ = "archive not open for reading";
            return false;
        }
        const int idx = mz_zip_reader_locate_file( &zip_, name.c_str(), nullptr, 0 );
        if ( idx < 0 ) {
            error_ = "member not found: '" + name + "'";
            return false;
        }
        size_t size = 0;
        void*  p    = mz_zip_reader_extract_to_heap( &zip_, static_cast<mz_uint>( idx ), &size, 0 );
        if ( !p ) {
            if ( size == 0 ) {
                out.clear();
                return true;
            }
            error_ = "failed to extract member '" + name + "'";
            return false;
        }
        out.assign( static_cast<const char*>( p ), static_cast<const char*>( p ) + size );
        mz_free( p );
        return true;
    }

    /**
     * @brief TODO
     * @param[in] name [const std::string&] TODO
     * @param[in,out] out [std::string&] TODO
     * @return [bool] TODO
     */
    bool readMemberString( const std::string& name, std::string& out ) const {
        std::vector<char> bytes;
        if ( !readMember( name, bytes ) ) return false;
        out.assign( bytes.data(), bytes.size() );
        return true;
    }

    /**
     * @brief TODO
     * @param[in] name [const std::string&] TODO
     * @return [bool] TODO
     */
    bool hasMember( const std::string& name ) const {
        if ( mode_ != Mode::Read || !open_ ) return false;
        return mz_zip_reader_locate_file( &zip_, name.c_str(), nullptr, 0 ) >= 0;
    }

    /**
     * @brief TODO
     * @return [std::vector<std::string>] TODO
     */
    std::vector<std::string> listMembers() const {
        std::vector<std::string> names;
        if ( mode_ != Mode::Read || !open_ ) return names;
        const mz_uint n = mz_zip_reader_get_num_files( &zip_ );
        for ( mz_uint i = 0; i < n; i++ ) {
            mz_zip_archive_file_stat st;
            if ( mz_zip_reader_file_stat( &zip_, i, &st ) && !st.m_is_directory ) names.emplace_back( st.m_filename );
        }
        return names;
    }

    /**
     * @brief TODO
     * @return [bool] TODO
     */
    bool finalize() {
        if ( mode_ != Mode::Write || !open_ ) {
            error_ = "archive not open for writing";
            return false;
        }
        if ( !mz_zip_writer_finalize_archive( &zip_ ) ) {
            error_ = "failed to finalize archive";
            return false;
        }
        return true;
    }

    /**
     * @brief TODO
     */
    void close() {
        if ( !open_ ) return;
        if ( mode_ == Mode::Write )
            mz_zip_writer_end( &zip_ );
        else if ( mode_ == Mode::Read )
            mz_zip_reader_end( &zip_ );
        open_ = false;
    }

    /**
     * @brief TODO
     * @return [const std::string&] TODO
     */
    const std::string& error() const { return error_; }

   private:
    mutable mz_zip_archive zip_{}; ///< TODO
    /**
     * @brief TODO
     */
    enum class Mode { None, Read, Write };
    Mode    mode_ = Mode::None; ///< TODO
    bool    open_ = false; ///< TODO
    mutable std::string error_; ///< TODO
};

/**
 * @brief Renders a manifest as the `manifest.json` document.
 * @param[in] m [const PhoenixManifest&] TODO
 * @return [nlohmann::json] TODO
 */
nlohmann::json manifestToJson( const PhoenixManifest& m ) {
    nlohmann::json j;
    j["schema_version"]  = m.schema_version;
    j["phoenix_version"] = m.version;
    j["git_commit"]      = m.git_commit;
    j["profile"]         = m.profile;
    j["created"]         = m.created;
    j["hostname"]        = m.hostname;
    j["backend"]         = m.backend;
    j["device"]          = m.device;
    j["precision"]       = m.precision;
    j["grid"]            = { { "N", m.N }, { "L", m.L }, { "subgrids", m.subgrids }, { "boundary", m.boundary } };
    j["iterator"]        = m.iterator;
    j["execution_mode"]  = m.execution_mode.empty() ? std::string( "sequential" ) : m.execution_mode;
    j["rng"]             = { { "engine", m.rng_engine }, { "seed", m.rng_seed }, { "step", m.rng_step } };
    j["matrix_format"]   = m.matrix_format.empty() ? std::string( "npy" ) : m.matrix_format;
    j["members"]         = {
        { "config_runstring", "present" },
        { "state", m.has_state ? "present" : "absent" },
        { "matrices", m.matrices },
        { "provenance", m.has_provenance ? "present" : "absent" },
        { "timeline", m.has_timeline ? "present" : "absent" },
        { "layout", m.has_layout ? "present" : "absent" },
        { "panels", m.has_panels ? "present" : "absent" },
        { "snapshots", m.snapshots },
        { "system_definition", m.has_system_definition ? "present" : "absent" },
    };
    j["system"]          = { { "name", m.system_name },
                             { "hash", m.system_hash },
                             { "definition", m.has_system_definition ? "present" : "absent" } };
    return j;
}

/**
 * @brief Reads a manifest document, defaulting every field a schema-1 file lacks.
 * @param[in] j [const nlohmann::json&] TODO
 * @return [PhoenixManifest] TODO
 */
PhoenixManifest manifestFromJson( const nlohmann::json& j ) {
    PhoenixManifest m;
    m.schema_version = j.value( "schema_version", 1 );
    m.version        = j.value( "phoenix_version", std::string() );
    m.git_commit     = j.value( "git_commit", std::string() );
    m.profile        = j.value( "profile", std::string() );
    m.created        = j.value( "created", std::string() );
    m.hostname       = j.value( "hostname", std::string() );
    m.backend        = j.value( "backend", std::string() );
    m.device         = j.value( "device", std::string() );
    m.precision      = j.value( "precision", std::string() );
    m.iterator       = j.value( "iterator", std::string() );
    m.execution_mode = j.value( "execution_mode", std::string( "sequential" ) );
    m.matrix_format  = j.value( "matrix_format", std::string( "npy" ) );
    if ( j.contains( "grid" ) ) {
        const auto& g = j["grid"];
        m.N         = g.value( "N", std::vector<int>{} );
        m.L         = g.value( "L", std::vector<double>{} );
        m.subgrids  = g.value( "subgrids", std::vector<int>{} );
        m.boundary  = g.value( "boundary", std::vector<std::string>{} );
    }
    if ( j.contains( "rng" ) ) {
        const auto& r = j["rng"];
        m.rng_engine  = r.value( "engine", std::string() );
        m.rng_seed    = r.value( "seed", static_cast<std::uint32_t>( 0 ) );
        m.rng_step    = r.value( "step", static_cast<std::uint32_t>( 0 ) );
    }
    if ( j.contains( "members" ) ) {
        const auto& mb = j["members"];
        if ( mb.contains( "matrices" ) && mb["matrices"].is_array() )
            m.matrices = mb["matrices"].get<std::vector<std::string>>();
        if ( mb.contains( "snapshots" ) && mb["snapshots"].is_array() )
            m.snapshots = mb["snapshots"].get<std::vector<std::string>>();
        m.has_state    = mb.value( "state", std::string( "absent" ) ) == "present";
        m.has_timeline = mb.value( "timeline", std::string( "absent" ) ) == "present";
        m.has_layout   = mb.value( "layout", std::string( "absent" ) ) == "present";
        m.has_panels   = mb.value( "panels", std::string( "absent" ) ) == "present";
        m.has_provenance = mb.value( "provenance", std::string( "absent" ) ) == "present";
        m.has_system_definition = mb.value( "system_definition", std::string( "absent" ) ) == "present";
    }
    if ( j.contains( "system" ) ) {
        const auto& sy = j["system"];
        m.system_name = sy.value( "name", std::string() );
        m.system_hash = sy.value( "hash", std::string() );
        if ( sy.value( "definition", std::string( "absent" ) ) == "present" )
            m.has_system_definition = true;
    }
    m.saved_precision = m.precision;
    m.saved_N         = m.N;
    return m;
}

/**
 * @brief Renders the `provenance.json` document for a save.
 * @param[in] in [const PhoenixSaveData&] TODO
 * @param[in] m [const PhoenixManifest&] TODO
 * @return [std::string] TODO
 */
std::string buildProvenance( const PhoenixSaveData& in, const PhoenixManifest& m ) {
    nlohmann::json j;
    j["phoenix_version"] = in.version.empty() ? PHOENIX_VERSION : in.version;
    j["git_commit"]      = in.git_commit.empty() ? GIT_COMMIT : in.git_commit;
    j["created"]         = m.created;
    j["hostname"]        = in.hostname;
    j["backend"]         = in.backend;
    j["device"]          = in.device;
    j["precision"]       = in.precision;
    j["grid"]            = { { "N", in.N }, { "L", in.L } };
    j["iterator"]        = in.iterator;
    j["execution_mode"]  = in.execution_mode.empty() ? std::string( "sequential" ) : in.execution_mode;
    j["rng"]             = { { "engine", in.rng_engine }, { "seed", in.rng_seed } };
    return j.dump( 2 );
}

/**
 * @brief Resolves a manifest container token, defaulting to `npy`.
 * @param[in] name [const std::string&] TODO
 * @return [Output::MatrixFormat] TODO
 */
Output::MatrixFormat manifestFormat( const std::string& name ) {
    Output::MatrixFormat fmt;
    if ( Output::parseFormatToken( name, fmt ) ) return fmt;
    return Output::MatrixFormat::Npy;
}

/**
 * @brief Archive member name for a logical matrix under `dir`.
 * @param[in] dir [const char*] TODO
 * @param[in] name [const std::string&] TODO
 * @param[in] fmt [Output::MatrixFormat] TODO
 * @return [std::string] TODO
 */
std::string matrixMemberName( const char* dir, const std::string& name, Output::MatrixFormat fmt ) {
    return std::string( dir ) + name + "." + Output::extensionFor( fmt );
}

/**
 * @brief Reads and decodes one matrix member.
 * @param[in] archive [const PhoenixArchive&] TODO
 * @param[in] member [const std::string&] TODO
 * @param[in] name [const std::string&] Logical matrix name stored on `m`.
 * @param[in] fmt [Output::MatrixFormat] Container the payload is encoded in.
 * @param[in,out] m [PhoenixMatrix&] TODO
 * @param[in,out] err [std::string&] TODO
 * @return [bool] TODO
 */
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

/**
 * @brief Reads a snapshot's `snapshots/<id>.json` and its matrices.
 * @param[in] archive [const PhoenixArchive&] TODO
 * @param[in] id [const std::string&] TODO
 * @param[in] fmt [Output::MatrixFormat] TODO
 * @param[in,out] snap [PhoenixSnapshot&] TODO
 * @param[in,out] err [std::string&] TODO
 * @return [bool] TODO
 */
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
    } catch ( const nlohmann::json::exception& ex ) {
        err = "snapshot '" + id + "': " + ex.what();
        return false;
    }
    return true;
}

/**
 * @brief Encodes one matrix in the project's container format.
 * @param[in] m [const PhoenixMatrix&] TODO
 * @param[in] fmt [Output::MatrixFormat] TODO
 * @return [std::vector<char>] TODO
 */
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

/**
 * @brief Lists the matrix names stored under `dir` in any supported container.
 * @param[in] archive [const PhoenixArchive&] TODO
 * @param[in] dir [const std::string&] TODO
 * @return [std::vector<std::string>] TODO
 */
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

/**
 * @brief Resamples a matrix onto a different grid by nearest-neighbour lookup.
 * @param[in] src [const PhoenixMatrix&] TODO
 * @param[in] rows [std::size_t] TODO
 * @param[in] cols [std::size_t] TODO
 * @return [PhoenixMatrix] TODO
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

bool PhoenixProject::save( const std::string& path, const PhoenixSaveData& in, std::string& err ) {
    PhoenixArchive archive;
    if ( !archive.openWrite( path ) ) {
        err = archive.error();
        return false;
    }

    PhoenixManifest m;
    m.schema_version = kSchemaVersion;
    m.profile        = profileToString( in.profile );
    m.version        = in.version;
    m.git_commit     = in.git_commit;
    m.hostname       = in.hostname;
    m.backend        = in.backend;
    m.device         = in.device;
    m.precision      = in.precision;
    m.iterator       = in.iterator;
    m.execution_mode = in.execution_mode;
    m.rng_engine     = in.rng_engine;
    m.rng_seed       = in.rng_seed;
    m.rng_step       = in.rng_step;
    m.N              = in.N;
    m.subgrids       = in.subgrids;
    m.L              = in.L;
    m.boundary       = in.boundary;
    m.matrix_format  = in.matrix_format.empty() ? std::string( "npy" ) : in.matrix_format;
    m.saved_precision = in.precision;
    m.saved_N         = in.N;
    if ( in.profile != PhoenixProfile::ConfigOnly ) {
        for ( const auto& mat : in.matrices ) m.matrices.push_back( mat.name );
        m.has_state = in.has_state;
    }
    if ( in.profile == PhoenixProfile::Full )
        for ( const auto& snap : in.snapshots ) m.snapshots.push_back( snap.id );
    m.has_layout    = !in.layout_ini.empty();
    m.has_timeline  = !in.timeline_json.empty();
    m.has_panels    = !in.panels_json.empty();
    m.has_provenance = true;
    m.created       = nowStringIso();
    m.system_name = in.system_name;
    m.system_hash = in.system_hash.empty() && !in.system_definition.empty()
                        ? hashSystem( in.system_definition )
                        : in.system_hash;
    m.has_system_definition = !in.system_definition.empty();

    const Output::MatrixFormat matrix_fmt = manifestFormat( m.matrix_format );

    if ( !archive.writeMemberString( kManifest, manifestToJson( m ).dump( 2 ) ) ) {
        err = archive.error();
        return false;
    }

    if ( !archive.writeMemberString( kConfig, in.runstring ) ) {
        err = archive.error();
        return false;
    }

    if ( !in.system_definition.empty() ) {
        if ( !archive.writeMemberString( kSystemDef, in.system_definition ) ) {
            err = archive.error();
            return false;
        }
    }

    const std::string prov = in.provenance_json.empty() ? buildProvenance( in, m ) : in.provenance_json;
    if ( !archive.writeMemberString( kProvenance, prov ) ) {
        err = archive.error();
        return false;
    }

    if ( in.profile != PhoenixProfile::ConfigOnly ) {
        if ( in.has_state ) {
            nlohmann::json st;
            st["t"]            = in.t;
            st["dt"]           = in.dt;
            st["iteration"]    = in.iteration;
            st["rng"]          = { { "engine", in.rng_engine }, { "seed", in.rng_seed }, { "step", in.rng_step } };
            st["resume_ready"] = true;
            if ( !archive.writeMemberString( kState, st.dump( 2 ) ) ) {
                err = archive.error();
                return false;
            }
        }
        for ( const auto& mat : in.matrices ) {
            std::vector<char> bytes = serializeMatrixMember( mat, matrix_fmt );
            if ( !archive.writeMember( matrixMemberName( kMatricesDir, mat.name, matrix_fmt ), bytes.data(), bytes.size() ) ) {
                err = archive.error();
                return false;
            }
        }
    }

    if ( in.profile == PhoenixProfile::Full ) {
        if ( !in.layout_ini.empty() && !archive.writeMemberString( kLayout, in.layout_ini ) ) {
            err = archive.error();
            return false;
        }
        if ( !in.panels_json.empty() && !archive.writeMemberString( kPanels, in.panels_json ) ) {
            err = archive.error();
            return false;
        }
        if ( !in.timeline_json.empty() && !archive.writeMemberString( kTimeline, in.timeline_json ) ) {
            err = archive.error();
            return false;
        }
        for ( const auto& snap : in.snapshots ) {
            nlohmann::json sj;
            sj["id"]       = snap.id;
            sj["label"]    = snap.label;
            sj["time"]     = snap.time;
            sj["N_c"]      = snap.N_c;
            sj["N_r"]      = snap.N_r;
            nlohmann::json params = nlohmann::json::object();
            if ( !snap.params_json.empty() ) {
                auto parsed = nlohmann::json::parse( snap.params_json, nullptr, false );
                if ( !parsed.is_discarded() ) params = std::move( parsed );
            }
            sj["params"] = params;
            sj["envelopes"] = snap.envelopes;
            nlohmann::json names = nlohmann::json::array();
            for ( const auto& mm : snap.matrices ) names.push_back( mm.name );
            sj["matrices"] = names;
            if ( !archive.writeMemberString( kSnapshotsDir + snap.id + ".json", sj.dump( 2 ) ) ) {
                err = archive.error();
                return false;
            }
            for ( const auto& mm : snap.matrices ) {
                std::vector<char> bytes = serializeMatrixMember( mm, matrix_fmt );
                if ( !archive.writeMember( matrixMemberName( kSnapshotsDir, snap.id + "_" + mm.name, matrix_fmt ),
                                           bytes.data(), bytes.size() ) ) {
                    err = archive.error();
                    return false;
                }
            }
        }
    }

    if ( !archive.finalize() ) {
        err = archive.error();
        return false;
    }
    archive.close();
    return true;
}

bool PhoenixProject::load( const std::string& path, PhoenixLoadData& out, std::string& err ) {
    out = PhoenixLoadData{};
    PhoenixArchive archive;
    if ( !archive.openRead( path ) ) {
        err = archive.error();
        return false;
    }

    std::string manifest_str;
    if ( !archive.readMemberString( kManifest, manifest_str ) ) {
        err = archive.error();
        return false;
    }
    nlohmann::json mj;
    try {
        mj = nlohmann::json::parse( manifest_str );
    } catch ( const nlohmann::json::exception& ex ) {
        err = std::string( "manifest.json: " ) + ex.what();
        return false;
    }
    out.manifest = manifestFromJson( mj );

    if ( out.manifest.schema_version > kSchemaVersion ) {
        err = "project was written by a NEWER PHOENIX (manifest schema " +
              std::to_string( out.manifest.schema_version ) + " > supported " +
              std::to_string( kSchemaVersion ) + "); this binary cannot read it gracefully.";
        return false;
    }

    if ( !archive.readMemberString( kConfig, out.config_runstring ) ) {
        err = archive.error();
        return false;
    }

    out.system_name = out.manifest.system_name;
    out.system_hash = out.manifest.system_hash;
    archive.readMemberString( kSystemDef, out.system_definition );

    std::string sstr;
    if ( archive.readMemberString( kState, sstr ) ) {
        try {
            auto j                  = nlohmann::json::parse( sstr );
            out.state.present       = true;
            out.state.t             = j.value( "t", 0.0 );
            out.state.dt            = j.value( "dt", 0.0 );
            out.state.iteration     = j.value( "iteration", static_cast<std::uint64_t>( 0 ) );
            if ( j.contains( "rng" ) ) {
                auto& r                = j["rng"];
                out.state.rng_engine   = r.value( "engine", std::string() );
                out.state.rng_seed     = r.value( "seed", static_cast<std::uint32_t>( 0 ) );
                out.state.rng_step     = r.value( "step", static_cast<std::uint32_t>( 0 ) );
            }
        } catch ( const nlohmann::json::exception& ex ) {
            err = std::string( "state.json: " ) + ex.what();
            return false;
        }
    }

    const Output::MatrixFormat matrix_fmt = manifestFormat( out.manifest.matrix_format );

    std::vector<std::string> matrix_names = out.manifest.matrices;
    if ( matrix_names.empty() ) matrix_names = matrixNamesInDir( archive, kMatricesDir );
    for ( const auto& name : matrix_names ) {
        PhoenixMatrix m;
        if ( !readMatrixMember( archive, matrixMemberName( kMatricesDir, name, matrix_fmt ), name, matrix_fmt, m, err ) )
            return false;
        out.matrices.push_back( std::move( m ) );
    }

    archive.readMemberString( kLayout, out.layout_ini );
    archive.readMemberString( kPanels, out.panels_json );
    archive.readMemberString( kTimeline, out.timeline_json );
    archive.readMemberString( kProvenance, out.provenance_json );

    for ( const auto& id : out.manifest.snapshots ) {
        PhoenixSnapshot snap;
        if ( !readSnapshot( archive, id, matrix_fmt, snap, err ) ) return false;
        out.snapshots.push_back( std::move( snap ) );
    }

    out.ok = true;
    return true;
}

bool PhoenixProject::readConfigRunstring( const std::string& path, std::string& runstring, std::string& err ) {
    runstring.clear();
    PhoenixArchive archive;
    if ( !archive.openRead( path ) ) {
        err = archive.error();
        return false;
    }
    return archive.readMemberString( kConfig, runstring ) || ( err = archive.error(), false );
}

bool PhoenixProject::readManifest( const std::string& path, PhoenixManifest& manifest, std::string& err ) {
    PhoenixArchive archive;
    if ( !archive.openRead( path ) ) {
        err = archive.error();
        return false;
    }
    std::string manifest_str;
    if ( !archive.readMemberString( kManifest, manifest_str ) ) {
        err = archive.error();
        return false;
    }
    nlohmann::json mj;
    try {
        mj = nlohmann::json::parse( manifest_str );
    } catch ( const nlohmann::json::exception& ex ) {
        err = std::string( "manifest.json: " ) + ex.what();
        return false;
    }
    manifest = manifestFromJson( mj );
    if ( manifest.schema_version > kSchemaVersion ) {
        err = "project was written by a NEWER PHOENIX (manifest schema " +
              std::to_string( manifest.schema_version ) + " > supported " +
              std::to_string( kSchemaVersion ) + "); this binary cannot read it gracefully.";
        return false;
    }
    return true;
}

bool PhoenixProject::readSystemDefinition( const std::string& path, std::string& name, std::string& text,
                                           std::string& err ) {
    name.clear();
    text.clear();
    PhoenixArchive archive;
    if ( !archive.openRead( path ) ) {
        err = archive.error();
        return false;
    }
    std::string manifest_str;
    if ( archive.readMemberString( kManifest, manifest_str ) ) {
        try {
            const auto j = nlohmann::json::parse( manifest_str );
            if ( j.contains( "system" ) ) name = j["system"].value( "name", std::string() );
        } catch ( const nlohmann::json::exception& ) {
        }
    }
    archive.readMemberString( kSystemDef, text );
    return true;
}

std::string PhoenixProject::hashSystem( const std::string& text ) {
    return DSL::hex64( DSL::fnv1a64( text ) );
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
