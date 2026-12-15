/**
 * @file run_manifest.cpp
 * @brief Builds and writes the `manifest.json` sidecar beside a run's output.
 */

#include "system/run_manifest.hpp"

#include "compute/device.hpp"
#include "system/definition/active_system.hpp"
#include "system/phoenix_project.hpp"
#include "system/run_summary.hpp"
#include "system/system_parameters.hpp"
#include "solver/solver.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#ifndef PHOENIX_VERSION
/**
 * @brief Build version string; defaults to "unknown" when not supplied by the build.
 */
#define PHOENIX_VERSION "unknown"
#endif
#ifndef GIT_COMMIT
/**
 * @brief Git commit hash of the build; defaults to "unknown" when not supplied by the build.
 */
#define GIT_COMMIT "unknown"
#endif

namespace PHOENIX::RunManifest {

namespace {

/**
 * @brief Current UTC time as an ISO-8601 `YYYY-MM-DDTHH:MM:SSZ` string.
 * @return [std::string] Current UTC time with second resolution, e.g. "2026-11-10T14:03:00Z".
 */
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

/**
 * @brief The `summary` object of the final manifest.
 * @param[in] s [const RunSummary&] End-of-run figures; the `matrices` rows become the per-matrix statistics.
 * @return [nlohmann::json] Outcome, clock, memory, configuration and per-matrix peak, mean and ranges.
 */
nlohmann::json summaryJson( const RunSummary& s ) {
    nlohmann::json j;
    j["outcome"]    = s.failed ? "failed" : s.completed ? "completed" : "stopped";
    if ( !s.error.empty() ) j["error"] = s.error;
    j["t_ps"]       = { { "reached", s.t_reached }, { "end", s.t_max } };
    j["dt_ps"]      = s.dt;
    j["iterations"] = s.iterations;
    j["wall_s"]     = { { "preparation", s.preparation_s }, { "steady", s.wall_s } };
    j["steady"]     = { { "sim_ps", s.steady_sim_s }, { "iterations", s.steady_iters },
                        { "ms_per_iteration", s.steady_iters > 0 ? s.wall_s * 1e3 / (double)s.steady_iters : 0.0 },
                        { "ps_per_s", s.wall_s > 0.0 ? s.steady_sim_s / s.wall_s : 0.0 } };
    j["memory_mb"]  = { { "device_peak", s.device_mb }, { "host_peak", s.host_mb } };
    nlohmann::json rows = nlohmann::json::array();
    for ( const RunSummaryMatrix& m : s.matrices )
        rows.push_back( { { "matrix", m.label }, { "complex", m.is_complex },
                          { "max_abs", m.stats.max_abs }, { "max_abs2", m.stats.max_abs2 },
                          { "mean_abs", m.stats.mean_abs },
                          { "re_range", { m.stats.min_re, m.stats.max_re } },
                          { "im_range", { m.stats.min_im, m.stats.max_im } } } );
    j["matrices"] = rows;
    return j;
}

}

bool writeRunManifest( const SystemParameters& system, const Solver* solver,
                       const std::string& dir, bool final, const RunSummary* summary ) {
    try {
        if ( dir.empty() ) return false;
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
            { "boundary", { formatBoundarySpec( system.p.boundary_x ),
                            formatBoundarySpec( system.p.boundary_y ) } },
            { "subgrids", { (int)system.p.subgrids_columns, (int)system.p.subgrids_rows } },
        };

        doc["iterator"]       = system.iterator;
        doc["execution_mode"] = executionModeName( system.execution_mode );
        doc["rng"] = { { "engine", system.rng_engine }, { "seed", system.random_seed } };

        doc["runstring"] = system.toRunstring();

        const std::string sys_name =
            system.system_name.empty() ? System::activeSystemSourceName() : system.system_name;
        doc["system"] = { { "name", sys_name },
                          { "hash", PhoenixProject::hashSystem( System::activeSystemText() ) } };

        nlohmann::json matrices = nlohmann::json::array();
        nlohmann::json scalars  = nlohmann::json::array();
        nlohmann::json analysis = nlohmann::json::array();
        nlohmann::json patches  = nlohmann::json::array();
        bool history = system.do_output_history_matrix;

        if ( final ) {
            for ( const auto& m : System::activeDocument().matrices ) {
                if ( !m.output ) continue;
                if ( m.only_when && system.guardValue( *m.only_when ) == 0 ) continue;
                matrices.push_back( m.fileName() );
            }
            if ( solver ) {
                for ( const auto& kv : solver->cache_map_scalar ) scalars.push_back( kv.first );
            }
            std::error_code ec;
            const std::filesystem::path adir = std::filesystem::path( base ) / "analysis";
            if ( std::filesystem::is_directory( adir, ec ) ) {
                for ( const auto& entry : std::filesystem::directory_iterator( adir, ec ) ) {
                    if ( entry.is_regular_file( ec ) ) analysis.push_back( entry.path().filename().string() );
                }
            }
            if ( !system.zones.empty() ) {
                const std::filesystem::path root( base );
                for ( const auto& entry : std::filesystem::recursive_directory_iterator( root, ec ) ) {
                    const std::string file = entry.path().filename().string();
                    if ( entry.is_regular_file( ec ) && file.find( ".patches." ) != std::string::npos )
                        patches.push_back( entry.path().lexically_relative( root ).generic_string() );
                }
                std::sort( patches.begin(), patches.end() );
            }
        }

        doc["outputs"] = { { "matrices", matrices },
                           { "scalars", scalars },
                           { "analysis", analysis },
                           { "history", history },
                           { "matrices_dir", history ? ( "matrices/" + system.filehandler.matricesBatch() ) : std::string() } };

        if ( !system.zones.empty() ) {
            nlohmann::json zones = nlohmann::json::array();
            for ( const Zones::Zone& z : system.zones )
                zones.push_back( { { "level", z.level }, { "x0", z.x0 }, { "y0", z.y0 }, { "x1", z.x1 }, { "y1", z.y1 } } );
            doc["zones"] = zones;
            doc["outputs"]["patches"] = patches;
        }

        if ( final && summary ) doc["summary"] = summaryJson( *summary );

        std::error_code dir_ec;
        std::filesystem::create_directories( base, dir_ec );
        std::ofstream f( base + "manifest.json" );
        if ( !f.is_open() ) return false;
        f << doc.dump( 2 );
        return true;
    } catch ( ... ) {
        return false;
    }
}

}
