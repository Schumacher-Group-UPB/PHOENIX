/**
 * @file bench_runs.cpp
 * @brief Production batch mode: one full runstring per spec line, plus the batch manifest.
 */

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
/**
 * @brief Fallback version string when the build does not define it.
 */
#define PHOENIX_VERSION "unknown"
#endif
#ifndef GIT_COMMIT
/**
 * @brief Fallback commit hash when the build does not define it.
 */
#define GIT_COMMIT "unknown"
#endif

namespace PHOENIX::BenchRuns {

namespace {

/**
 * @brief Removes any `--path`, `--workspace` or `--outputPath` pair from a spec line.
 * The file handler resolves these keys with findInArgvLast, so the `--path` the batch appends
 * would otherwise lose to one written on the line. Removing them keeps a line valid on its own,
 * and keeps the recorded argv independent of where the line was first used.
 * @param[in] toks [const std::vector<std::string>&] Whitespace-split tokens of one spec line.
 * @return [std::vector<std::string>] The tokens without those pairs.
 */
std::vector<std::string> stripPath( const std::vector<std::string>& toks ) {
    std::vector<std::string> out;
    out.reserve( toks.size() );
    for ( std::size_t i = 0; i < toks.size(); ++i ) {
        if ( toks[i] == "--path" || toks[i] == "--workspace" || toks[i] == "--outputPath" ) {
            ++i;
            continue;
        }
        out.push_back( toks[i] );
    }
    return out;
}

/**
 * @brief Prepares a spec line for an interactive GUI launch.
 * @param[in] toks [const std::vector<std::string>&] Whitespace-split tokens of one spec line.
 * @return [std::vector<std::string>] The line with the headless switches removed and `-start` present.
 * @note The batch keyword, not the line, decides whether a window opens: `-headless`,
 * `-norender` and `-nosfml` all set SystemParameters::disableRender and the GUI would silently
 * run headless.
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

/**
 * @brief Zero-pads a run index to three digits for the directory name.
 * @param[in] n [int] Run index.
 * @return [std::string] Index padded with leading zeros to at least three digits.
 */
std::string zeroPad( int n ) {
    std::ostringstream os;
    os << std::setw( 3 ) << std::setfill( '0' ) << n;
    return os.str();
}

/**
 * @brief Current UTC time as an ISO-8601 `YYYY-MM-DDTHH:MM:SSZ` string.
 * @return [std::string] Current UTC time.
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
 * @brief Replaces the batch manifest through a sibling temp file.
 * The manifest is a convenience for consumers that read the batch index, and it is refreshed
 * after every run so a crash keeps the finished entries. The rename keeps a reader from seeing a
 * half-written document, and no write failure is allowed to fail the batch.
 * @param[in] path [const std::string&] Destination file of the manifest.
 * @param[in] doc [const nlohmann::json&] Manifest document to write.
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

}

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
            batch_doc["runs"][slot]["runstring"] = run_system.toRunstring();
            batch_doc["runs"][slot]["system"]    = run_system.system_name;
            batch_doc["runs"][slot]["precision"] = DSL::precisionCeilingName( run_system.precision );
            batch_doc["runs"][slot]["backend"]   = run_system.backend;
            batch_doc["runs"][slot]["device"]    = run_system.cuda_device;
            if ( render ) batch_doc["runs"][slot]["gui"] = true;
            writeBatchManifest( manifest_path, batch_doc );
            if ( render ) {
                rc = PHOENIX::GuiMode::run( run_system, PHOENIX::ProjectDirective{}, {}, false );
            } else {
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

}
