#include <deque>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "system/filehandler.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/escape_sequences.hpp"

// Expand `--config <file>` arguments into argv.
//
// The config files supply a BASE configuration: their tokens are placed right
// after argv[0], before the explicit command-line tokens, so a duplicate-aware
// (last-match) parser lets an explicit CLI token win over a config file and a
// config file win over an imported project (which is prepended later by
// applyProjectDirective). Every `--config <file>` pair is removed from the
// forwarded argv, so no config token can be misread as a positional value.
//
// Multiple `--config` files are read in order (a later file overrides an earlier
// one); a missing or unreadable file is warned about and skipped without
// aborting the remaining files.
std::vector<std::string> PHOENIX::expandConfigTokens( std::vector<std::string> args ) {
    std::vector<std::string> configs;
    std::vector<std::string> cli;
    cli.reserve( args.size() );

    for ( std::size_t i = 0; i < args.size(); ++i ) {
        const std::string& tok = args[i];
        if ( i > 0 && tok == "--config" ) {
            if ( i + 1 < args.size() ) {
                configs.push_back( args[++i] );
            } else {
                PHOENIX::print::warn( "--config given without a file; ignoring.", PHOENIX::print::Style::ColorText );
            }
            continue;
        }
        cli.push_back( tok );
    }

    std::vector<std::string> out;
    out.push_back( cli.empty() || cli[0].empty() ? "PHOENIX" : cli[0] );

    for ( const std::string& config : configs ) {
        PHOENIX::print::info( "Reading configs from file: '" + config + "'", PHOENIX::print::Style::Secondary );

        if ( config.empty() || !std::filesystem::exists( config ) ) {
            PHOENIX::print::warn( "Config file '" + config + "' does not exist. Skipping.", PHOENIX::print::Style::ColorText );
            continue;
        }
        std::ifstream file( config );
        if ( !file.is_open() ) {
            PHOENIX::print::warn( "Config file '" + config + "' could not be opened. Skipping.", PHOENIX::print::Style::ColorText );
            continue;
        }

        std::string line;
        while ( std::getline( file, line ) ) {
            for ( std::string& word : PHOENIX::CLIO::tokenizeConfigLine( line ) )
                out.push_back( std::move( word ) );
            out.emplace_back( " " ); // line separator (keyword blocks rely on it)
        }
    }

    // Explicit tokens (config pairs already removed), in their original order.
    for ( std::size_t i = 1; i < cli.size(); ++i )
        out.push_back( cli[i] );
    return out;
}

std::vector<char*> PHOENIX::readConfigFromFile( int argc, char** argv ) {
    std::vector<std::string> args;
    args.reserve( (std::size_t)argc );
    for ( int i = 0; i < argc; ++i )
        args.emplace_back( argv[i] ? argv[i] : "" );

    std::vector<std::string> expanded = expandConfigTokens( std::move( args ) );

    // Synthesized tokens must outlive the returned pointers. A deque keeps its
    // elements address-stable across push_back, so a later call can reuse it
    // safely; the buffer is consumed immediately by the caller.
    static std::deque<std::string> owned;
    std::vector<char*>             buffer;
    buffer.reserve( expanded.size() );
    for ( std::string& token : expanded ) {
        owned.push_back( std::move( token ) );
        buffer.push_back( owned.back().data() );
    }
    return buffer;
}
