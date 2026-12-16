/**
 * @file cli_policy.cpp
 * @brief Parser for the `--cli` keyword block and the `-headless` shorthand.
 */

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>
#include "system/system_parameters.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/cli_clause_helpers.hpp"

using PHOENIX::cli::isBlockSeparator;

void PHOENIX::parseCliPolicy( int argc, char** argv, CliConfig& cli ) {
    bool progress_explicit = false;
    bool loglevel_explicit = false;

    int flag_idx = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "-cli", "--cli" }, argc, argv );
    if ( flag_idx != -1 ) {
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        bool kw = false;
        std::string sval;
        for ( int i = flag_idx + 1; i < block_end; ) {
            const int before = i;
            if ( isBlockSeparator( argv[i] ) ) { i++; continue; }

            kw = false;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "verbose", kw ) ) {
                cli.loglevel = CliConfig::LogLevel::Debug; loglevel_explicit = true; continue;
            }
            kw = false;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "less", kw ) ) {
                cli.loglevel = CliConfig::LogLevel::Info; loglevel_explicit = true;
                cli.progress = CliConfig::Progress::Milestones; progress_explicit = true; continue;
            }
            kw = false;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "mute", kw ) ) {
                cli.loglevel = CliConfig::LogLevel::Error; loglevel_explicit = true;
                cli.progress = CliConfig::Progress::Off; progress_explicit = true; continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "loglevel", sval, "cli" ) ) {
                if ( sval == "error" )                              cli.loglevel = CliConfig::LogLevel::Error;
                else if ( sval == "warn" || sval == "warning" )     cli.loglevel = CliConfig::LogLevel::Warn;
                else if ( sval == "info" )                          cli.loglevel = CliConfig::LogLevel::Info;
                else if ( sval == "debug" )                         cli.loglevel = CliConfig::LogLevel::Debug;
                else if ( sval == "trace" )                         cli.loglevel = CliConfig::LogLevel::Trace;
                else PHOENIX::print::warn( "Unknown --cli loglevel '" + sval + "' (expected error|warn|info|debug|trace); ignored" );
                loglevel_explicit = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "progress", sval, "cli" ) ) {
                if ( sval == "live" )            cli.progress = CliConfig::Progress::Live;
                else if ( sval == "milestones" ) cli.progress = CliConfig::Progress::Milestones;
                else if ( sval == "json" )       cli.progress = CliConfig::Progress::Json;
                else if ( sval == "plain" )      cli.progress = CliConfig::Progress::Plain;
                else if ( sval == "off" )        cli.progress = CliConfig::Progress::Off;
                else PHOENIX::print::warn( "Unknown --cli progress '" + sval + "' (expected live|milestones|json|plain|off); ignored" );
                progress_explicit = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "every", cli.every, "cli" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "logttl", cli.log_ttl, "cli" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "logs", cli.log_lines, "cli" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "width", cli.width, "cli" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "logfile", cli.logfile, "cli" ) ) continue;
            kw = false;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "nologfile", kw ) ) { cli.logfile.clear(); continue; }
            kw = false;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "nocolor", kw ) ) { cli.color = CliConfig::Color::Never; continue; }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "color", sval, "cli" ) ) {
                if ( sval == "auto" )        cli.color = CliConfig::Color::Auto;
                else if ( sval == "always" ) cli.color = CliConfig::Color::Always;
                else if ( sval == "never" )  cli.color = CliConfig::Color::Never;
                else PHOENIX::print::warn( "Unknown --cli color '" + sval + "' (expected auto|always|never); ignored" );
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "symbols", sval, "cli" ) ) {
                if ( sval == "blocks" )      cli.symbols = CliConfig::Symbols::Blocks;
                else if ( sval == "shade" )  cli.symbols = CliConfig::Symbols::Shade;
                else if ( sval == "line" )   cli.symbols = CliConfig::Symbols::Line;
                else if ( sval == "ascii" )  cli.symbols = CliConfig::Symbols::Ascii;
                else if ( sval == "none" )   cli.symbols = CliConfig::Symbols::None;
                else PHOENIX::print::warn( "Unknown --cli symbols '" + sval + "' (expected blocks|shade|line|ascii|none); ignored" );
                continue;
            }

            if ( i == before ) {
                PHOENIX::print::warn( "Unknown --cli keyword '" + std::string( argv[i] ) + "' ignored" );
                i++;
            }
        }
    }

    if ( !cli.logfile.empty() ) {
        const std::filesystem::path lf( cli.logfile );
        if ( lf.is_relative() ) {
            std::string base;
            for ( const char* flag : { "--path", "--workspace", "--outputPath" } ) {
                const int idx = PHOENIX::CLIO::findInArgv( flag, argc, argv );
                if ( idx != -1 && idx + 1 < argc && argv[idx + 1][0] != '-' ) {
                    base = argv[idx + 1];
                }
            }
            if ( !base.empty() ) {
                std::filesystem::path dir( base );
                cli.logfile = ( dir / lf ).string();
            }
        }
    }

    if ( PHOENIX::CLIO::findInArgv( "-headless", argc, argv ) != -1 ) {
        if ( !progress_explicit ) cli.progress = CliConfig::Progress::Milestones;
        if ( !loglevel_explicit ) cli.loglevel = CliConfig::LogLevel::Info;
    }

    cli.log_lines = std::clamp( cli.log_lines, 0, 20 );
}
