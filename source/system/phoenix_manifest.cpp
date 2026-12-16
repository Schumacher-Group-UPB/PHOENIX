/**
 * @file phoenix_manifest.cpp
 * @brief Manifest and provenance JSON codec for the `.phoenix` project container.
 */

#include <chrono>
#include <ctime>

#include <nlohmann/json.hpp>

#include "system/detail/phoenix_project_internal.hpp"

#ifndef PHOENIX_VERSION
    /**
     * @brief Version string recorded in `provenance.json` when the caller supplies none.
     */
    #define PHOENIX_VERSION "unknown"
#endif
#ifndef GIT_COMMIT
    /**
     * @brief Git commit recorded in `provenance.json` when the caller supplies none.
     */
    #define GIT_COMMIT "unknown"
#endif

namespace PHOENIX::detail {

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
        { "patches", m.patches },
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
        if ( mb.contains( "patches" ) && mb["patches"].is_array() )
            m.patches = mb["patches"].get<std::vector<std::string>>();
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

}
