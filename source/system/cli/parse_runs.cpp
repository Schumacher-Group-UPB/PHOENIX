/**
 * @file parse_runs.cpp
 * @brief The `--harness` and `--runs` clause parsers.
 */

#include <cstdlib>
#include <stdexcept>
#include <string>
#include "system/system_parameters.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"

void PHOENIX::SystemParameters::parseHarnessClause( int argc, char** argv ) {
    int flag_idx = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "-harness", "--harness" }, argc, argv );
    if ( flag_idx != -1 ) {
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        int i = flag_idx + 1;
        if ( i < block_end ) harness.spec = argv[i++];
        for ( ; i < block_end; ) {
            const int before = i;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "warmup", harness.warmup, "harness" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "reps", harness.reps, "harness" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "path", harness.path, "harness" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "detail", harness.detail ) ) continue;
            if ( i == before ) {
                PHOENIX::print::warn( "Unknown --harness keyword '" + std::string( argv[i] ) + "' ignored" );
                i++;
            }
        }
        if ( harness.spec.empty() )
            PHOENIX::print::error( "--harness needs a spec file as its first argument" );
        else
            PHOENIX::print::info( "Benchmark harness: spec='" + harness.spec + "'  warmup=" + std::to_string( harness.warmup ) +
                                                     "  reps=" + std::to_string( harness.reps ) + "  path=" + ( harness.path.empty() ? "<--path>/benchmarks/ (default)" : "'" + harness.path + "'" ) +
                                                     ( harness.detail ? "  detail" : "" ) );
    }
}

void PHOENIX::SystemParameters::parseRunsClause( int argc, char** argv ) {
    const int flag_idx = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "-runs", "--runs" }, argc, argv );
    if ( flag_idx != -1 ) {
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        int       i = flag_idx + 1;
        if ( i < block_end ) runs.spec = argv[i++];
        for ( ; i < block_end; ) {
            const int before = i;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "path", runs.path, "runs" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "name", runs.name, "runs" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "continue-on-error", runs.continue_on_error ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "gui", runs.gui ) ) {
                while ( i < block_end ) {
                    const std::string value = argv[i];
                    if ( value == "all" ) {
                        runs.gui_runs.clear();
                        ++i;
                        continue;
                    }
                    char* end = nullptr;
                    const long index = std::strtol( argv[i], &end, 10 );
                    if ( !end || *end != '\0' ) break;
                    if ( index >= 0 ) runs.gui_runs.push_back( (int)index );
                    ++i;
                }
                continue;
            }
            if ( std::string( argv[i] ) == "skip" ) {
                ++i;
                while ( i < block_end ) {
                    char* end = nullptr;
                    const long value = std::strtol( argv[i], &end, 10 );
                    if ( !end || *end != '\0' ) break;
                    runs.skip.push_back( (int)value );
                    ++i;
                }
                continue;
            }
            if ( i == before ) {
                PHOENIX::print::warn( "Unknown --runs keyword '" + std::string( argv[i] ) + "' ignored" );
                i++;
            }
        }
        if ( runs.spec.empty() ) {
            PHOENIX::print::error( "--runs needs a spec file as its first argument" );
        } else {
            std::string gui_text;
            if ( runs.gui ) {
                gui_text = "  gui";
                if ( !runs.gui_runs.empty() ) {
                    gui_text += " (";
                    for ( std::size_t k = 0; k < runs.gui_runs.size(); ++k )
                        gui_text += ( k ? " " : "" ) + std::to_string( runs.gui_runs[k] );
                    gui_text += ")";
                }
            }
            PHOENIX::print::info( "Production batch: spec='" + runs.spec + "'  path=" +
                                  ( runs.path.empty() ? "<--path> (default)" : "'" + runs.path + "'" ) +
                                  ( runs.continue_on_error ? "  continue-on-error" : "" ) + gui_text );
        }
    }
}

void PHOENIX::SystemParameters::parseCompareClause( int argc, char** argv ) {
    const int flag_idx = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "-compare", "--compare" }, argc, argv );
    if ( flag_idx == -1 ) return;
    const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
    int i = flag_idx + 1;
    if ( i < block_end ) compare.a = argv[i++];
    if ( i < block_end ) compare.b = argv[i++];
    while ( i < block_end ) {
        const int before = i;
        if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "delta", compare.delta, "compare" ) ) continue;
        if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "out", compare.name, "compare" ) ) continue;
        if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "normalize", compare.normalize ) ) continue;
        if ( i == before ) {
            PHOENIX::print::warn( "Unknown --compare keyword '" + std::string( argv[i] ) + "' ignored" );
            i++;
        }
    }
    if ( compare.a.empty() || compare.b.empty() )
        throw std::runtime_error( "--compare needs two matrix files: --compare <A> <B> [delta diff|abs|phase|abs2] [normalize] [out <name>]" );
    if ( compare.delta != "diff" && compare.delta != "abs" && compare.delta != "phase" && compare.delta != "abs2" )
        throw std::runtime_error( "--compare delta must be diff, abs, phase or abs2 (got '" + compare.delta + "')" );
}
