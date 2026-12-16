/**
 * @file parse_benchmark.cpp
 * @brief The `--benchmark` clause parser, covering the runtime benchmark and `benchmark kernels`.
 */

#include <string>
#include "system/system_parameters.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/cli_clause_helpers.hpp"

using PHOENIX::cli::parseSizeBytes;

void PHOENIX::SystemParameters::parseBenchmarkClause( int argc, char** argv ) {
    int flag_idx = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "-benchmark", "--benchmark" }, argc, argv );
    if ( flag_idx != -1 && flag_idx + 1 < argc && std::string( argv[flag_idx + 1] ) == "kernels" ) {
        auto& kb = benchmark.kernels;
        kb.enabled = true;
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        bool nocold = false;
        for ( int i = flag_idx + 2; i < block_end; ) {
            const int before = i;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "reps", kb.reps, "benchmark kernels" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "batch", kb.batch, "benchmark kernels" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "warmup", kb.warmup, "benchmark kernels" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "maxorder", kb.maxorder, "benchmark kernels" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "flushmb", kb.flushmb, "benchmark kernels" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "filter", benchmark.filter, "benchmark kernels" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "path", benchmark.path, "benchmark kernels" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "nocold", nocold ) ) continue;
            if ( i == before ) {
                PHOENIX::print::warn( "Unknown --benchmark kernels keyword '" + std::string( argv[i] ) + "' ignored" );
                i++;
            }
        }
        if ( nocold ) kb.cold = false;
        benchmark.enabled = false;
        PHOENIX::print::info( "Isolated kernel benchmark: warmup=" + std::to_string( kb.warmup ) +
                                                 "  batch=" + std::to_string( kb.batch ) + "  reps=" + std::to_string( kb.reps ) +
                                                 "  maxorder=" + ( kb.maxorder > 0 ? std::to_string( kb.maxorder ) : std::string( "<iterator k_max>" ) ) +
                                                 ( kb.cold ? "  hot+cold" : "  hot only" ) +
                                                 ( kb.flushmb > 0 ? "  flush=" + std::to_string( kb.flushmb ) + "MB" : "" ) +
                                                 ( benchmark.filter.empty() ? "" : "  filter='" + benchmark.filter + "'" ) +
                                                 ( benchmark.path.empty() ? "" : "  path='" + benchmark.path + "'" ) );
    } else if ( flag_idx != -1 ) {
        benchmark.enabled = true;
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        bool verbose = false;
        std::string max_space_text;
        for ( int i = flag_idx + 1; i < block_end; ) {
            const int before = i;
            std::string from_text, to_text;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "from", from_text, "benchmark" ) ) {
                benchmark.from = parseQuantityArg( from_text, Units::Dim::Time, "benchmark from" );
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "to", to_text, "benchmark" ) ) {
                benchmark.to = parseQuantityArg( to_text, Units::Dim::Time, "benchmark to" );
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "filter", benchmark.filter, "benchmark" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "path", benchmark.path, "benchmark" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "peak", benchmark.peak_gbs, "benchmark" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "every", benchmark.every, "benchmark" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "warmup", benchmark.warmup, "benchmark" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "iter", benchmark.iter, "benchmark" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "max-space", max_space_text, "benchmark" ) ) {
                benchmark.max_space = parseSizeBytes( max_space_text );
                if ( benchmark.max_space == 0 )
                    PHOENIX::print::warn( "Invalid --benchmark max-space value '" + max_space_text + "' — using default 1 GB" );
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "verbose", verbose ) ) continue;
            if ( i == before ) {
                PHOENIX::print::warn( "Unknown --benchmark keyword '" + std::string( argv[i] ) + "' ignored" );
                i++;
            }
        }
        benchmark.verbose = verbose ? 1 : 0;
        PHOENIX::print::info( "Benchmarking enabled" + ( benchmark.filter.empty() ? "" : "  filter='" + benchmark.filter + "'" ) +
                                                 "  window=[" + PHOENIX::CLIO::to_str( benchmark.from ) + ".." +
                                                 ( benchmark.to > 0.0 ? PHOENIX::CLIO::to_str( benchmark.to ) : std::string( "t_end" ) ) + "] ps" +
                                                 ( benchmark.path.empty() ? "" : "  path='" + benchmark.path + "'" ) +
                                                 ( benchmark.warmup > 0 ? "  warmup=" + std::to_string( benchmark.warmup ) : "" ) +
                                                 ( benchmark.iter > 0 ? "  iter=" + std::to_string( benchmark.iter ) : "" ) +
                                                 "  max-space=" + std::to_string( benchmark.maxSpaceBytes() / ( 1024ull * 1024 ) ) + "MB" +
                                                 ( benchmark.verbose ? "  verbose" : "" ) );
    }
}
