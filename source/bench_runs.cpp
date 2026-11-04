#include "bench_runs.hpp"

#include "dsl/kernel_format.hpp"
#include "gui_mode.hpp"
#include "harness.hpp"
#include "misc/commandline_io.hpp"
#include "session/simulation_session.hpp"
#include "system/filehandler.hpp"
#include "misc/print.hpp"
#include "system/phoenix_cli.hpp"
#include "system/system_parameters.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <ctime>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#ifndef PHOENIX_VERSION
#define PHOENIX_VERSION "unknown"
#endif
#ifndef GIT_COMMIT
#define GIT_COMMIT "unknown"
#endif

namespace PHOENIX::BenchRuns {

namespace {

/**
 * @brief Drop any `--path <value>` from a spec line so the batch's own per-run
 *        directory wins.
 *
 * The file handler resolves `--path`/`--workspace`/`--outputPath` with
 * `findInArgvLast`, so an appended `--path` would override a line's own path.
 * Removing it anyway keeps a spec line valid on its own (a copied line writes
 * into the batch root, not into the directory of some earlier batch) and keeps
 * the recorded argv independent of where the line was first used.
 */
std::vector<std::string> stripPath( const std::vector<std::string>& toks ) {
    std::vector<std::string> out;
    out.reserve( toks.size() );
    for ( std::size_t i = 0; i < toks.size(); ++i ) {
        if ( toks[i] == "--path" || toks[i] == "--workspace" || toks[i] == "--outputPath" ) {
            ++i; // skip the value as well
            continue;
        }
        out.push_back( toks[i] );
    }
    return out;
}

/**
 * @brief Prepare a spec line for an interactive GUI launch.
 *
 * The batch keyword is an execution-time request, so any token that turns the
 * window off on the line itself is dropped: `-headless`, `-norender` and
 * `-nosfml` all set SystemParameters::disableRender, and PhoenixGUI then
 * silently runs headless. `-start` makes the GUI begin the run immediately
 * instead of opening the Setup workspace.
 */
std::vector<std::string> guiTokens( const std::vector<std::string>& toks ) {
    std::vector<std::string> out;
    out.reserve( toks.size() + 1 );
    bool has_start = false;
    for ( const auto& token : toks ) {
        if ( token == "-headless" || token == "-norender" || token == "-nosfml" ) continue;
        if ( token == "-start" ) has_start = true;
        out.push_back( token );
    }
    if ( !has_start ) out.push_back( "-start" );
    return out;
}

std::string zeroPad( int n ) {
    std::ostringstream os;
    os << std::setw( 3 ) << std::setfill( '0' ) << n;
    return os.str();
}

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

/**
 * @brief Write the batch manifest through a sibling temp file.
 *
 * The manifest is a convenience for consumers (pyphoenix, HPC tooling): it
 * records one entry per spec line, refreshed after every run so a crash keeps
 * the finished entries. Never let a write failure fail the batch.
 */
void writeBatchManifest( const std::string& path, const nlohmann::json& doc ) {
    try {
        const std::string tmp = path + ".tmp";
        {
            std::ofstream f( tmp );
            if ( !f.is_open() ) return;
            f << doc.dump( 2 );
        }
        std::error_code ec;
        std::filesystem::remove( path, ec );
        std::filesystem::rename( tmp, path, ec );
    } catch ( ... ) {
    }
}

} // namespace

int run( const SystemParameters& system ) {
    const auto& cfg = system.runs;

    std::ifstream spec( cfg.spec );
    if ( !spec.is_open() ) {
        PHOENIX::print::error( "Cannot open --runs spec file " + cfg.spec );
        return 1;
    }

    std::vector<std::vector<std::string>> configs;
    std::string line;
    while ( std::getline( spec, line ) ) {
        // Same tokenizer as every other runstring source: double-quoted
        // segments stay one token (`--name "two words"`), `\"`/`\\` are
        // unescaped inside quotes, and `#` outside quotes starts a comment.
        auto toks = PHOENIX::CLIO::tokenizeConfigLine( line );
        if ( toks.empty() || toks[0][0] == '#' ) continue;
        configs.push_back( std::move( toks ) );
    }
    if ( configs.empty() ) {
        PHOENIX::print::error( "--runs spec contains no runstrings" );
        return 1;
    }

    std::string root = cfg.path.empty() ? system.filehandler.outputPath : cfg.path;
    if ( root.empty() ) root = "./";
    if ( root.back() != '/' && root.back() != '\\' ) root += '/';
    std::error_code ec;
    std::filesystem::create_directories( root, ec );

    const std::string name = cfg.name.empty() ? std::string( "run" ) : cfg.name;

    // Batch manifest: <root>/<name>.manifest.json. Named after the batch so
    // several batches can share a root without overwriting each other's index.
    const std::string manifest_path = root + name + ".manifest.json";
    nlohmann::json batch_doc;
    batch_doc["schema"]          = 1;
    batch_doc["name"]            = name;
    batch_doc["spec"]            = cfg.spec;
    batch_doc["created"]         = nowIso();
    batch_doc["phoenix_version"] = std::string( PHOENIX_VERSION );
    batch_doc["git_commit"]      = std::string( GIT_COMMIT );
    batch_doc["runs"]            = nlohmann::json::array();
    writeBatchManifest( manifest_path, batch_doc );

    PHOENIX::print::info( "Production batch: " + std::to_string( configs.size() ) + " run(s) from '" +
                          cfg.spec + "' into '" + root + "'" +
                          ( cfg.continue_on_error ? "  (continue-on-error)" : "" ) );
    PHOENIX::print::info( "Batch manifest: " + manifest_path );
    if ( cfg.gui ) {
        std::string which = cfg.gui_runs.empty() ? "all executed runs" : "indices";
        if ( !cfg.gui_runs.empty() )
            for ( int index : cfg.gui_runs ) which += " " + std::to_string( index );
        PHOENIX::print::info( "Batch GUI: " + which + " (close each window to continue)" );
    }

    int failures = 0;
    int skipped  = 0;
    int index    = 0;
    for ( const auto& toks : configs ) {
        const std::string id      = zeroPad( index );
        const std::string run_dir = root + name + "_" + id + "/";
        std::filesystem::create_directories( run_dir, ec );

        // A skipped line still reserves its index (and therefore its directory
        // name) so a resumed batch keeps every run where it was. pyphoenix's
        // `skip_existing=True` fills this list.
        if ( std::find( cfg.skip.begin(), cfg.skip.end(), index ) != cfg.skip.end() ) {
            batch_doc["runs"].push_back( { { "id", id },
                                           { "path", run_dir },
                                           { "status", "skipped" },
                                           { "finished", nowIso() } } );
            writeBatchManifest( manifest_path, batch_doc );
            PHOENIX::print::info( "[" + std::to_string( index + 1 ) + "/" +
                                  std::to_string( configs.size() ) + "] " + run_dir + "  (skipped)" );
            ++skipped;
            ++index;
            continue;
        }

        batch_doc["runs"].push_back( { { "id", id },
                                       { "path", run_dir },
                                       { "status", "running" },
                                       { "started", nowIso() } } );
        const std::size_t slot = batch_doc["runs"].size() - 1;
        writeBatchManifest( manifest_path, batch_doc );
        const bool render = cfg.gui &&
                            ( cfg.gui_runs.empty() ||
                              std::find( cfg.gui_runs.begin(), cfg.gui_runs.end(), index ) != cfg.gui_runs.end() );
        std::vector<std::string> args;
        args.reserve( toks.size() + 4 );
        args.push_back( "phoenix" );
        const std::vector<std::string> line = stripPath( toks );
        for ( const auto& t : ( render ? guiTokens( line ) : line ) ) args.push_back( t );
        args.push_back( "--path" );
        args.push_back( run_dir );
        // Expand `--config <file>` per spec line, exactly as process argv is
        // expanded in main(): the file supplies the base configuration and the
        // line's own tokens win. Without this a spec line containing --config
        // silently ran the built-in defaults.
        args = PHOENIX::expandConfigTokens( std::move( args ) );

        std::vector<char*> argv;
        argv.reserve( args.size() );
        for ( auto& a : args ) argv.push_back( a.data() );

        PHOENIX::print::info( "[" + std::to_string( index + 1 ) + "/" + std::to_string( configs.size() ) +
                              "] " + run_dir + ( render ? "  (gui)" : "" ) );

        const auto started = std::chrono::steady_clock::now();
        int rc = 1;
        std::string error;
        try {
            SystemParameters run_system( (int)argv.size(), argv.data() );
            // Identity is recorded BEFORE the run so a crash still leaves a
            // reproducible entry behind.
            batch_doc["runs"][slot]["runstring"] = run_system.toRunstring();
            batch_doc["runs"][slot]["system"]    = run_system.system_name;
            batch_doc["runs"][slot]["precision"] = DSL::precisionCeilingName( run_system.precision );
            batch_doc["runs"][slot]["backend"]   = run_system.backend;
            batch_doc["runs"][slot]["device"]    = run_system.cuda_device;
            if ( render ) batch_doc["runs"][slot]["gui"] = true;
            writeBatchManifest( manifest_path, batch_doc );
            if ( render ) {
                // The per-line directory is already unique, so the GUI must not
                // append another run_NNN level: the batch layout stays flat and
                // pyphoenix can read this run like any headless one.
                rc = PHOENIX::GuiMode::run( run_system, PHOENIX::ProjectDirective{}, {}, /*auto_suffix=*/false );
            } else {
                // Process-global flag: a preceding GUI line must not make this
                // headless run write into a run_NNN subfolder.
                PHOENIX::SimulationSession::setOutputAutoSuffix( false );
                rc = PHOENIX::Harness::runSimulation( run_system, PHOENIX::ProjectDirective{} );
            }
        } catch ( const std::exception& e ) {
            error = e.what();
            PHOENIX::print::error( "Run " + std::to_string( index ) + " failed: " + error );
            rc = 1;
        } catch ( ... ) {
            error = "unknown exception";
            PHOENIX::print::error( "Run " + std::to_string( index ) + " failed: unknown exception" );
            rc = 1;
        }

        const double duration =
            std::chrono::duration<double>( std::chrono::steady_clock::now() - started ).count();
        auto& record = batch_doc["runs"][slot];
        record["status"]      = rc == 0 ? "done" : "failed";
        record["returncode"]  = rc;
        record["finished"]    = nowIso();
        record["duration_s"]  = duration;
        if ( !error.empty() ) record["error"] = error;
        writeBatchManifest( manifest_path, batch_doc );

        if ( rc != 0 ) {
            ++failures;
            if ( !cfg.continue_on_error ) {
                PHOENIX::print::error( "Aborting batch after failed run " + std::to_string( index ) +
                                       " (pass continue-on-error to keep going)" );
                break;
            }
        }
        ++index;
    }

    PHOENIX::print::info( "Production batch finished: " + std::to_string( index ) + " run(s) executed, " +
                          std::to_string( failures ) + " failure(s)" +
                          ( skipped > 0 ? ", " + std::to_string( skipped ) + " skipped" : "" ) );
    return failures == 0 ? 0 : 1;
}

} // namespace PHOENIX::BenchRuns

