/**
 * @file parse_jit.cpp
 * @brief The `--jit` and `--autotune` clause parsers.
 */

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include "system/system_parameters.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/cli_clause_helpers.hpp"

using PHOENIX::cli::isBlockSeparator;

void PHOENIX::SystemParameters::parseJitClause( int argc, char** argv ) {
    int flag_idx = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "-jit", "--jit" }, argc, argv );
    if ( flag_idx != -1 ) {
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        bool kw = false;
        bool saw_keyword = false;
        std::string stall_text;
        const auto is_jit_keyword = []( const std::string& t ) {
            return t == "nostall" || t == "stall" || t == "stallfor" ||
                   t == "alwaysrecompile" || t == "cache" || t == "nocache" ||
                   t == "noprewarm" || t == "workers" || t == "verbose" ||
                   t == "debug" || t == "kernels" || t == "path" ||
                   t == "stdout" || t == "cuda" || t == "asm" || isBlockSeparator( t.c_str() );
        };
        for ( int i = flag_idx + 1; i < block_end; ) {
            const int before = i;
            if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "nostall", kw ) ) {
                jit.stall = JitConfig::Stall::No;
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "stall", kw ) ) {
                jit.stall = JitConfig::Stall::Always;
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "stallfor", stall_text, "jit" ) ) {
                jit.stall_for = parseQuantityArg( stall_text, Units::Dim::Time, "jit stallfor" );
                jit.stall = jit.stall_for > Type::real( 0 ) ? JitConfig::Stall::After : JitConfig::Stall::Always;
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "alwaysrecompile", jit.always_recompile ) ) {
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "cache", jit.cache_dir, "jit" ) ) {
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "nocache", kw ) ) {
                jit.no_cache = true;
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "noprewarm", kw ) ) {
                jit.prewarm = false;
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "workers", jit.workers, "jit" ) ) {
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "verbose", jit.verbose ) ) {
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "debug", kw ) ||
                 PHOENIX::CLIO::matchKeyword( argv, block_end, i, "kernels", kw ) ) {
                jit.debug.dump_kernels = true;
                saw_keyword = true;
                if ( i < block_end && !is_jit_keyword( argv[i] ) ) jit.debug.filter = argv[i++];
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "path", jit.debug.path, "jit" ) ) {
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "stdout", jit.debug.to_stdout ) ) {
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "cuda", jit.debug.dump_cuda ) ) {
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "asm", jit.debug.dump_asm ) ) {
                saw_keyword = true;
                continue;
            }
            if ( i == before ) {
                PHOENIX::print::warn( "Unknown --jit keyword '" + std::string( argv[i] ) + "' ignored" );
                i++;
            }
        }
        if ( !saw_keyword )
            PHOENIX::print::warn( "--jit given without a keyword — using the defaults" );
        if ( jit.workers < 0 ) {
            PHOENIX::print::warn( "--jit workers must not be negative — using the default (--threads)" );
            jit.workers = 0;
        }
        if ( jit.no_cache && !jit.cache_dir.empty() )
            PHOENIX::print::warn( "--jit nocache overrides cache '" + jit.cache_dir + "'" );
        PHOENIX::print::info( std::string( "JIT policy: " ) +
                             ( jit.stall == JitConfig::Stall::Always ? "stall"
                               : jit.stall == JitConfig::Stall::After
                                   ? "stallfor " + PHOENIX::CLIO::to_str( jit.stall_for ) + " ps"
                                   : "nostall" ) +
                             ( jit.no_cache ? "  nocache"
                                            : ( jit.cache_dir.empty() ? "" : "  cache='" + jit.cache_dir + "'" ) ) +
                             ( jit.always_recompile ? "  alwaysrecompile" : "" ) +
                             ( jit.prewarm ? "" : "  noprewarm" ) +
                             ( jit.workers > 1 ? "  workers=" + std::to_string( jit.workers ) : "" ) +
                             ( jit.verbose ? "  verbose" : "" ) );

        if ( jit.debug.dump_kernels )
            PHOENIX::print::info( "Kernel dumping enabled" +
                                  ( jit.debug.filter.empty() ? "" : "  filter='" + jit.debug.filter + "'" ) +
                                  ( jit.debug.path.empty() ? "" : "  path='" + jit.debug.path + "'" ) +
                                  ( jit.debug.dump_cuda ? "  +cuda" : "" ) +
                                  ( jit.debug.dump_asm ? "  +asm" : "" ) +
                                  ( jit.debug.to_stdout ? "  +stdout" : "" ) );
    }
}

void PHOENIX::SystemParameters::parseAutotuneClause( int argc, char** argv ) {
    int flag_idx = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "-autotune", "--autotune" }, argc, argv );
    if ( flag_idx != -1 ) {
        autotune.enabled = true;
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        bool kw = false;
        bool saw_keyword = false;
        for ( int i = flag_idx + 1; i < block_end; ) {
            const int before = i;
            if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "off", kw ) ) {
                autotune.enabled = false;
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "on", kw ) ) {
                autotune.enabled = true;
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "force", kw ) ) {
                autotune.force = true;
                autotune.enabled = true;
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "path", autotune.path, "autotune" ) ) {
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "warmup", autotune.warmup, "autotune" ) ) {
                saw_keyword = true;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "reps", autotune.reps, "autotune" ) ) {
                saw_keyword = true;
                continue;
            }
            if ( std::string( argv[i] ) == "blocks" ) {
                saw_keyword = true;
                autotune.block_sizes.clear();
                ++i;
                while ( i < block_end ) {
                    if ( isBlockSeparator( argv[i] ) ) break;
                    const std::string tok = argv[i];
                    if ( tok.empty() || tok[0] == '-' ) break;
                    bool ok = !tok.empty();
                    std::vector<Type::uint32> parsed;
                    std::size_t start = 0;
                    while ( ok && start <= tok.size() ) {
                        const std::size_t comma = tok.find( ',', start );
                        const std::string part = tok.substr( start, comma == std::string::npos ? std::string::npos : comma - start );
                        std::size_t consumed = 0;
                        try {
                            const long v = std::stol( part, &consumed );
                            if ( consumed != part.size() || v <= 0 || v > 65536 ) ok = false;
                            else parsed.push_back( (Type::uint32)v );
                        } catch ( const std::exception& ) {
                            ok = false;
                        }
                        if ( comma == std::string::npos ) break;
                        start = comma + 1;
                    }
                    if ( !ok || parsed.empty() ) break;
                    autotune.block_sizes.insert( autotune.block_sizes.end(), parsed.begin(), parsed.end() );
                    ++i;
                }
                if ( autotune.block_sizes.empty() )
                    PHOENIX::print::warn( "--autotune blocks needs at least one positive size; using the default candidate list." );
                continue;
            }
            if ( i == before ) {
                PHOENIX::print::warn( "Unknown --autotune keyword '" + std::string( argv[i] ) + "' ignored" );
                i++;
            }
        }
        if ( autotune.block_sizes.empty() )
            autotune.block_sizes = { 128, 256, 512, 1024 };
        if ( autotune.warmup < 0 ) {
            PHOENIX::print::warn( "--autotune warmup must be >= 0 — using 10" );
            autotune.warmup = 10;
        }
        if ( autotune.reps < 1 ) {
            PHOENIX::print::warn( "--autotune reps must be >= 1 — using 30" );
            autotune.reps = 30;
        }
        PHOENIX::print::info( std::string( "Autotuning: " ) + ( autotune.enabled ? "enabled" : "disabled" ) +
                             "  blocks=" + [&] {
                                 std::string s;
                                 for ( size_t i = 0; i < autotune.block_sizes.size(); ++i ) {
                                     if ( i ) s += ",";
                                     s += std::to_string( autotune.block_sizes[i] );
                                 }
                                 return s;
                             }() +
                             "  warmup=" + std::to_string( autotune.warmup ) + "  reps=" + std::to_string( autotune.reps ) +
                             ( autotune.force ? "  force=yes (ignoring cached result)" : "" ) +
                             "  report=" + ( autotune.path.empty() ? "<--path>/autotune.txt (default)" : "'" + autotune.path + "'" ) );
    }
}
