#include "bench_runs.hpp"

#include "harness.hpp"
#include "misc/print.hpp"
#include "system/phoenix_cli.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace PHOENIX::BenchRuns {

namespace {

std::vector<std::string> tokenize( const std::string& line ) {
    std::vector<std::string> out;
    std::istringstream       iss( line );
    std::string              tok;
    while ( iss >> tok ) out.push_back( tok );
    return out;
}

/**
 * @brief Drop any `--path <value>` from a spec line so the batch's own per-run
 *        directory wins (the parser resolves the FIRST --path, so appending one
 *        would not override a line that already carries one).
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

std::string zeroPad( int n ) {
    std::ostringstream os;
    os << std::setw( 3 ) << std::setfill( '0' ) << n;
    return os.str();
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
        auto toks = tokenize( line );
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

    PHOENIX::print::info( "Production batch: " + std::to_string( configs.size() ) + " run(s) from '" +
                          cfg.spec + "' into '" + root + "'" +
                          ( cfg.continue_on_error ? "  (continue-on-error)" : "" ) );

    int failures = 0;
    int index    = 0;
    for ( const auto& toks : configs ) {
        const std::string run_dir = root + name + "_" + zeroPad( index ) + "/";
        std::filesystem::create_directories( run_dir, ec );

        std::vector<std::string> args;
        args.reserve( toks.size() + 3 );
        args.push_back( "phoenix" );
        for ( const auto& t : stripPath( toks ) ) args.push_back( t );
        args.push_back( "--path" );
        args.push_back( run_dir );

        std::vector<char*> argv;
        argv.reserve( args.size() );
        for ( auto& a : args ) argv.push_back( a.data() );

        PHOENIX::print::info( "[" + std::to_string( index + 1 ) + "/" + std::to_string( configs.size() ) +
                              "] " + run_dir );
        int rc = 1;
        try {
            SystemParameters run_system( (int)argv.size(), argv.data() );
            rc = PHOENIX::Harness::runSimulation( run_system, PHOENIX::ProjectDirective{} );
        } catch ( const std::exception& e ) {
            PHOENIX::print::error( "Run " + std::to_string( index ) + " failed: " + std::string( e.what() ) );
            rc = 1;
        } catch ( ... ) {
            PHOENIX::print::error( "Run " + std::to_string( index ) + " failed: unknown exception" );
            rc = 1;
        }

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
                          std::to_string( failures ) + " failure(s)" );
    return failures == 0 ? 0 : 1;
}

} // namespace PHOENIX::BenchRuns
