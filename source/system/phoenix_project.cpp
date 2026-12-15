/**
 * @file phoenix_project.cpp
 * @brief Save, load and the single-member readers of the `.phoenix` project container.
 */

#include "system/phoenix_project.hpp"

#include "dsl/hash.hpp"
#include "misc/matrix_io.hpp"
#include "system/detail/phoenix_archive.hpp"
#include "system/detail/phoenix_project_internal.hpp"

#include <nlohmann/json.hpp>

#include <utility>

namespace PHOENIX {

using namespace detail;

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
        for ( const auto& p : in.patches ) m.patches.push_back( p.name );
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
        for ( const auto& p : in.patches ) {
            if ( !writePatchesMember( archive, patchesMemberName( kPatchesDir, p.name ), p.set, err ) ) return false;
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
            sj["zones"]    = snap.zones;
            nlohmann::json patch_names = nlohmann::json::array();
            for ( const auto& p : snap.patches ) patch_names.push_back( p.name );
            sj["patches"] = patch_names;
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
            for ( const auto& p : snap.patches ) {
                if ( !writePatchesMember( archive, patchesMemberName( kSnapshotsDir, snap.id + "_" + p.name ), p.set, err ) ) return false;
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

    for ( const auto& name : out.manifest.patches ) {
        PhoenixPatches p;
        if ( !readPatchesMember( archive, patchesMemberName( kPatchesDir, name ), name, p, err ) ) return false;
        out.patches.push_back( std::move( p ) );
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

}
