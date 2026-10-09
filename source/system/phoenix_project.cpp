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
    #define PHOENIX_VERSION "unknown"
#endif
#ifndef GIT_COMMIT
    #define GIT_COMMIT "unknown"
#endif

namespace PHOENIX {

// The manifest schema this binary writes and can read. A file written with a
// higher schema_version is rejected (newer PHOENIX may load older files, older
// PHOENIX rejects newer files gracefully).
namespace {
constexpr int            kSchemaVersion   = 2;
constexpr const char*    kManifest        = "manifest.json";
constexpr const char*    kConfig          = "config.runstring";
constexpr const char*    kState           = "state.json";
constexpr const char*    kProvenance      = "provenance.json";
constexpr const char*    kTimeline        = "timeline.json";
constexpr const char*    kLayout          = "layout.ini";
constexpr const char*    kPanels          = "panels.json";
constexpr const char*    kSystemDef       = "system.definition";
constexpr const char*    kMatricesDir     = "matrices/";
constexpr const char*    kSnapshotsDir    = "snapshots/";

std::string profileToString( PhoenixProfile p ) {
    switch ( p ) {
        case PhoenixProfile::ConfigOnly: return "config-only";
        case PhoenixProfile::ConfigState: return "config+state";
        case PhoenixProfile::Full: return "full";
    }
    return "config+state";
}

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

// --- Zip container (miniz) -------------------------------------------------
// A thin RAII wrapper over miniz's C API so the reader/writer below only sees
// named members. Chosen because the project already grabs everything through
// FetchContent and miniz is a single public-domain file.
class PhoenixArchive {
   public:
    PhoenixArchive() = default;
    ~PhoenixArchive() { close(); }
    PhoenixArchive( const PhoenixArchive& )            = delete;
    PhoenixArchive& operator=( const PhoenixArchive& ) = delete;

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

    bool writeMember( const std::string& name, const void* data, size_t size ) {
        if ( mode_ != Mode::Write || !open_ ) {
            error_ = "archive not open for writing";
            return false;
        }
        // Compress every member: matrix/output payloads are the bulk of the
        // archive and the small text members cost nothing to deflate.
        const int level = MZ_DEFAULT_LEVEL;
        if ( !mz_zip_writer_add_mem( &zip_, name.c_str(), data, size, level ) ) {
            error_ = "failed to write member '" + name + "'";
            return false;
        }
        return true;
    }

    bool writeMemberString( const std::string& name, const std::string& contents ) {
        return writeMember( name, contents.data(), contents.size() );
    }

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

    bool readMemberString( const std::string& name, std::string& out ) const {
        std::vector<char> bytes;
        if ( !readMember( name, bytes ) ) return false;
        out.assign( bytes.data(), bytes.size() );
        return true;
    }

    bool hasMember( const std::string& name ) const {
        if ( mode_ != Mode::Read || !open_ ) return false;
        return mz_zip_reader_locate_file( &zip_, name.c_str(), nullptr, 0 ) >= 0;
    }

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

    void close() {
        if ( !open_ ) return;
        if ( mode_ == Mode::Write )
            mz_zip_writer_end( &zip_ );
        else if ( mode_ == Mode::Read )
            mz_zip_reader_end( &zip_ );
        open_ = false;
    }

    const std::string& error() const { return error_; }

   private:
    mutable mz_zip_archive zip_{};
    enum class Mode { None, Read, Write };
    Mode    mode_ = Mode::None;
    bool    open_ = false;
    mutable std::string error_;
};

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
    // The container the matrices/* and snapshots/* members use ("npy"/"ash"/"txt").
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
    // The declared system (name + hash); the raw text is the
    // `system.definition` member.
    j["system"]          = { { "name", m.system_name },
                             { "hash", m.system_hash },
                             { "definition", m.has_system_definition ? "present" : "absent" } };
    return j;
}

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
    // Absent in a schema-1 file: matrices were always `.npy`.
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

// The container format a manifest records. Schema-1 files have none -> `.npy`.
Output::MatrixFormat manifestFormat( const std::string& name ) {
    Output::MatrixFormat fmt;
    if ( Output::parseFormatToken( name, fmt ) ) return fmt;
    return Output::MatrixFormat::Npy;
}

// Archive member for a logical matrix under `dir` in the project's format.
std::string matrixMemberName( const char* dir, const std::string& name, Output::MatrixFormat fmt ) {
    return std::string( dir ) + name + "." + Output::extensionFor( fmt );
}

// `name` is the logical matrix name ("wavefunction_plus"); the archive member is
// `<dir>/<name>.<ext>`. The payload is decoded in the project's container format.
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

std::vector<char> serializeMatrixMember( const PhoenixMatrix& m, Output::MatrixFormat fmt ) {
    Output::MatrixData data;
    data.complex = m.is_complex;
    data.rows    = m.rows;
    data.cols    = m.cols;
    if ( m.is_complex )
        data.cdata = m.complex_data;
    else
        data.rdata = m.real_data;
    return Output::serializeMatrix( fmt, data, /*precision=*/-1, /*header_text=*/{} );
}

// Names under `dir/` in any of the three supported containers.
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

// Nearest-neighbour grid resize (physical equivalence). Used by convertMatrices
// when a loaded grid differs from the current run's grid.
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

} // namespace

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
    // Only list state/matrices/snapshots this profile actually writes, so the
    // manifest checklist never claims a member the archive does not contain.
    if ( in.profile != PhoenixProfile::ConfigOnly ) {
        for ( const auto& mat : in.matrices ) m.matrices.push_back( mat.name );
        m.has_state = in.has_state;
    }
    if ( in.profile == PhoenixProfile::Full )
        for ( const auto& snap : in.snapshots ) m.snapshots.push_back( snap.id );
    m.has_layout    = !in.layout_ini.empty();
    m.has_timeline  = !in.timeline_json.empty();
    m.has_panels    = !in.panels_json.empty();
    m.has_provenance = true; // written for every profile below
    m.created       = nowStringIso();
    // The embedded system definition (every profile).
    m.system_name = in.system_name;
    m.system_hash = in.system_hash.empty() && !in.system_definition.empty()
                        ? hashSystem( in.system_definition )
                        : in.system_hash;
    m.has_system_definition = !in.system_definition.empty();

    // The container every matrices/* and snapshots/* member is written in.
    const Output::MatrixFormat matrix_fmt = manifestFormat( m.matrix_format );

    if ( !archive.writeMemberString( kManifest, manifestToJson( m ).dump( 2 ) ) ) {
        err = archive.error();
        return false;
    }

    if ( !archive.writeMemberString( kConfig, in.runstring ) ) {
        err = archive.error();
        return false;
    }

    // system.definition — every profile. Small text, and the exact provenance a
    // reproduction needs, so it is not gated on the profile.
    if ( !in.system_definition.empty() ) {
        if ( !archive.writeMemberString( kSystemDef, in.system_definition ) ) {
            err = archive.error();
            return false;
        }
    }

    // provenance.json — every profile (single source of truth for a run).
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
            st["resume_ready"] = true; // clock + RNG position are a resumable state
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

    // Schema compatibility: migrate forward (== current ok), reject newer.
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

    // The embedded system definition (optional; absent in an older project).
    // Name/hash come from the manifest.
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
    // The name lives in the manifest; the raw text in `system.definition`.
    std::string manifest_str;
    if ( archive.readMemberString( kManifest, manifest_str ) ) {
        try {
            const auto j = nlohmann::json::parse( manifest_str );
            if ( j.contains( "system" ) ) name = j["system"].value( "name", std::string() );
        } catch ( const nlohmann::json::exception& ) {
            // A malformed manifest is reported by load(); here it just means no
            // usable system name.
        }
    }
    archive.readMemberString( kSystemDef, text ); // absent on an older project
    return true;
}

std::string PhoenixProject::hashSystem( const std::string& text ) {
    return DSL::hex64( DSL::fnv1a64( text ) );
}

bool PhoenixProject::convertMatrices( PhoenixLoadData& out, const std::string& want_precision,
                                      const std::vector<int>& want_N, std::string& err ) {
    // Convert-on-mismatch. Host data is always fp64, so "precision conversion"
    // happens implicitly at device upload; the only real conversion here is a
    // grid resize. want_N is {N_c, N_r} (the manifest's grid order); a matrix is
    // stored rows=N_r (height) x cols=N_c (width).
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

} // namespace PHOENIX
