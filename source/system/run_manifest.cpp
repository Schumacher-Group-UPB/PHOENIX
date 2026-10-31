#include "system/run_manifest.hpp"

#include "compute/device.hpp"
#include "system/definition/active_system.hpp"
#include "system/phoenix_project.hpp"
#include "system/system_parameters.hpp"
#include "solver/solver.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#ifndef PHOENIX_VERSION
#define PHOENIX_VERSION "unknown"
#endif
#ifndef GIT_COMMIT
#define GIT_COMMIT "unknown"
#endif

namespace PHOENIX::RunManifest {

namespace {

/** @brief Current UTC time as an ISO-8601 `YYYY-MM-DDTHH:MM:SSZ` string. */
std::string nowIso() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t( now );
    std::tm tm{};
#if defined( _WIN32 )
    gmtime_s( &tm, &t );
#else
    gmtime_r( &t, &tm );
#endif
    std::ostringstream os;
    os << std::put_time( &tm, "%Y-%m-%dT%H:%M:%SZ" );
    return os.str();
}

} // namespace

bool writeRunManifest( const SystemParameters& system, const Solver* solver,
                       const std::string& dir, bool final ) {
    try {
        if ( dir.empty() ) return false;
        // `--output never`: no files at all, so the run's provenance file goes too.
        if ( system.outputDisabled() ) return false;
        std::string base = dir;
        if ( base.back() != '/' && base.back() != '\\' ) base += '/';

        nlohmann::json doc;
        doc["schema"]         = 1;
        doc["phoenix_version"] = std::string( PHOENIX_VERSION );
        doc["git_commit"]      = std::string( GIT_COMMIT );
        doc["created"]         = nowIso();

        doc["backend"]   = system.backend;
        const int dev_index = Compute::Device::selected( system.backend, system.cuda_device );
        const auto dev_info = Compute::Device::info( system.backend, dev_index < 0 ? system.cuda_device : dev_index );
        doc["device"] = { { "index", dev_index }, { "name", dev_info.name } };
        doc["precision"] = DSL::precisionCeilingName( system.precision );

        doc["grid"] = {
            { "N", { (int)system.p.N_c, (int)system.p.N_r } },
            { "L", { (double)system.p.L_x, (double)system.p.L_y } },
            // One spec per axis: "zero", "periodic" or "absorber <coeff>".
            { "boundary", { formatBoundarySpec( system.p.boundary_x ),
                            formatBoundarySpec( system.p.boundary_y ) } },
            { "subgrids", { (int)system.p.subgrids_columns, (int)system.p.subgrids_rows } },
        };

        doc["iterator"]       = system.iterator;
        doc["execution_mode"] = executionModeName( system.execution_mode );
        doc["rng"] = { { "engine", system.rng_engine }, { "seed", system.random_seed } };

        // Full canonical runstring (non-default-only, multi-line). Consumers such
        // as pyphoenix use it to match a finished run against the configuration
        // it was launched with, without reverse-parsing the argv themselves.
        doc["runstring"] = system.toRunstring();

        const std::string sys_name =
            system.system_name.empty() ? System::activeSystemSourceName() : system.system_name;
        doc["system"] = { { "name", sys_name },
                          { "hash", PhoenixProject::hashSystem( System::activeSystemText() ) } };

        // Outputs: only meaningful once the run has finalized. At init time the
        // lists are empty (the consumer can rely on the identity fields alone).
        nlohmann::json matrices = nlohmann::json::array();
        nlohmann::json scalars  = nlohmann::json::array();
        nlohmann::json analysis = nlohmann::json::array();
        bool history = system.do_output_history_matrix;

        if ( final ) {
            // Matrices the document flags for per-step output (guard-passing).
            for ( const auto& m : System::activeDocument().matrices ) {
                if ( !m.output ) continue;
                if ( m.only_when && system.guardValue( *m.only_when ) == 0 ) continue;
                matrices.push_back( m.fileName() );
            }
            // Scalar series actually accumulated (t plus every envelope group).
            if ( solver ) {
                for ( const auto& kv : solver->cache_map_scalar ) scalars.push_back( kv.first );
            }
            // Analysis files written under <outputPath>/analysis/.
            std::error_code ec;
            const std::filesystem::path adir = std::filesystem::path( base ) / "analysis";
            if ( std::filesystem::is_directory( adir, ec ) ) {
                for ( const auto& entry : std::filesystem::directory_iterator( adir, ec ) ) {
                    if ( entry.is_regular_file( ec ) ) analysis.push_back( entry.path().filename().string() );
                }
            }
        }

        doc["outputs"] = { { "matrices", matrices },
                           { "scalars", scalars },
                           { "analysis", analysis },
                           { "history", history },
                           { "matrices_dir", history ? ( "matrices/" + system.filehandler.matricesBatch() ) : std::string() } };

        std::error_code dir_ec;
        std::filesystem::create_directories( base, dir_ec );
        std::ofstream f( base + "manifest.json" );
        if ( !f.is_open() ) return false;
        f << doc.dump( 2 );
        return true;
    } catch ( ... ) {
        // The sidecar is a convenience: never let it fail a run.
        return false;
    }
}

} // namespace PHOENIX::RunManifest
