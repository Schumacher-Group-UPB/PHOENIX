/**
 * @file system_initialization.cpp
 * @brief Argument parsing and runstring reconstruction for SystemParameters.
 */

#include <memory>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <ranges>
#include <random>
#include <sstream>
#include <stdexcept>
#include <limits>
#include <thread>
#include "system/system_parameters.hpp"
#include "system/parameter_registry.hpp"
#include "system/filehandler.hpp"
#include "dsl/stencil_emitter.hpp"
#include "misc/matrix_io.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/escape_sequences.hpp"
#include "system/envelope.hpp"
#include "backend/backend.hpp"
#ifdef PHOENIX_BACKEND_CUDA
    #include "backend/cuda/cuda_availability.hpp"
#endif
#ifdef PHOENIX_BACKEND_VULKAN
    #include "backend/vulkan/vk_capabilities.hpp"
#endif
#include "omp.h"

namespace {

/**
 * @brief True for the config file's bare `" "` line-separator token.
 * readConfigFromFile() appends one token per config line. It is not
 * dash-prefixed, so keyword loops must skip it instead of ending the block on
 * it, or a keyword written on its own config line would be reported as unknown.
 * @param[in] token [const char*] TODO
 * @return [bool] TODO
 */
bool isBlockSeparator( const char* token ) {
    const std::string t( token ? token : "" );
    return t.find_first_not_of( " \t" ) == std::string::npos;
}

/**
 * @brief Splits a comma- or space-separated selection into tokens.
 * @param[in,out] dst [std::vector<std::string>&] TODO
 * @param[in] tok [const std::string&] TODO
 */
void appendSelectionToken( std::vector<std::string>& dst, const std::string& tok ) {
    std::string cur;
    for ( const char c : tok ) {
        if ( c == ',' || std::isspace( (unsigned char)c ) ) {
            if ( !cur.empty() ) { dst.push_back( cur ); cur.clear(); }
        } else {
            cur.push_back( c );
        }
    }
    if ( !cur.empty() ) dst.push_back( cur );
}

/**
 * @brief Parses a byte size such as `512mb` or `1g`.
 * @param[in] s [const std::string&] TODO
 * @return [size_t] Bytes, or 0 for an unknown suffix so the caller can fall back.
 */
size_t parseSizeBytes( const std::string& s ) {
    size_t i = 0;
    while ( i < s.size() && ( std::isdigit( (unsigned char)s[i] ) || s[i] == '.' ) ) i++;
    double val = 0.0;
    if ( i > 0 ) val = std::stod( s.substr( 0, i ) );
    std::string suf = s.substr( i );
    for ( auto& c : suf ) c = (char)std::tolower( (unsigned char)c );
    size_t mult = 1;
    if ( suf == "k" || suf == "kb" )          mult = 1024ull;
    else if ( suf == "m" || suf == "mb" )     mult = 1024ull * 1024;
    else if ( suf == "g" || suf == "gb" )     mult = 1024ull * 1024 * 1024;
    else if ( !suf.empty() && suf != "b" )    return 0;
    return (size_t)( val * mult );
}

/**
 * @brief Default host thread count, leaving one core for the solver and the OS.
 * @return [unsigned] 1 on a single-core or unknown machine, never 0.
 */
unsigned defaultOmpThreads() {
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 1 ? hw - 1 : 1u;
}

}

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

void PHOENIX::SystemParameters::init( int argc, char** argv ) {
    int index = 0;

    started_without_args = ( argc <= 1 );

    iterator = "RK4";
    execution_mode = ExecutionMode::Fused;
    execution_mode_explicit = false;
    hamilton_stencil = "5cell";
    hamilton_stencil_explicit = false;
    use_adaptive_timestep = false;
    imag_time_amplitude = 0.0;
    use_imaginary_time = false;
    random_seed = 0;
    omp_max_threads = defaultOmpThreads();
#ifdef _OPENMP
    omp_set_num_threads( (int)omp_max_threads );
#endif

    if ( PHOENIX::CLIO::findInArgv( "--test-backend-migration", argc, argv ) != -1 )
        test_backend_migration = true;

    if ( PHOENIX::CLIO::findInArgv( "--test-runstring-roundtrip", argc, argv ) != -1 )
        test_runstring_roundtrip = true;

    applySystemParameterValues( argc, argv );

    ParameterRegistry::applyParametersFromArgv( *this, argc, argv, true );

    if ( PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "outEvery" }, argc, argv, 0, "--" ) != -1 )
        throw std::runtime_error( "--outEvery has been replaced. Use `--output <WHAT> every <X[unit]>` (e.g. `--output all every 5ps`)." );
    if ( PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "fftEvery" }, argc, argv, 0, "--" ) != -1 )
        throw std::runtime_error( "--fftEvery has been replaced. Use `--fft every <X[unit]>` (e.g. `--fft every 10it`)." );

    if ( PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "tol" }, argc, argv, 0, "--" ) != -1 )
        throw std::runtime_error( "--tol has moved into --solver. Use `--solver <scheme> adaptive tol <T>`." );
    if ( PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "rkvdt" }, argc, argv, 0, "--" ) != -1 )
        throw std::runtime_error( "--rkvdt has moved into --solver. Use `--solver <scheme> adaptive min <dt> max <dt>`." );
    if ( PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "noiseType", "noiseCorrLength", "rngEngine" }, argc, argv, 0, "--" ) != -1 )
        throw std::runtime_error( "--noiseType/--noiseCorrLength/--rngEngine have moved into --noise. "
                                  "Use `--noise <gauss|random|perlin> [corr <length>] [engine <philox|curand>]`." );

    if ( PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "hbar" }, argc, argv, 0, "--" ) != -1 )
        throw std::runtime_error( "--hbar has been removed. Set the system's scaled constant instead, e.g. `--system gpscalar h_bar_s <value>`." );
    if ( PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "e", "electron_charge" }, argc, argv, 0, "--" ) != -1 )
        throw std::runtime_error( "--e has been removed. The electron charge only entered the scaled GP constants; set them directly, e.g. `--system gpscalar h_bar_s <value> m_eff <value>`." );
    if ( PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "m_e", "me", "electron_mass" }, argc, argv, 0, "--" ) != -1 )
        throw std::runtime_error( "--m_e has been removed. Set the system's effective mass instead, e.g. `--system gpscalar m_eff <value>`." );

    const auto parseCadenceClause = [&]( int i, int end, const char* what,
                                         bool& found, PHOENIX::Cadence& out ) {
        found = false;
        while ( i < end && isBlockSeparator( argv[i] ) ) ++i;
        if ( i >= end ) return i;
        const std::string tok = argv[i];
        if ( tok == "every" ) {
            ++i;
        } else if ( !tok.empty() && ( std::isdigit( (unsigned char)tok[0] ) || tok[0] == '.' ) ) {
        } else {
            return i;
        }
        while ( i < end && isBlockSeparator( argv[i] ) ) ++i;
        if ( i >= end ) {
            PHOENIX::print::warn( std::string( what ) + " every needs <X>; ignored." );
            return i;
        }
        Type::real  value = 0.0;
        std::string suffix;
        {
            const std::string vtok = argv[i];
            std::size_t       pos  = 0;
            try {
                value = std::stod( vtok, &pos );
            } catch ( ... ) {
                PHOENIX::print::warn( std::string( what ) + " every: '" + vtok + "' is not a number; ignored." );
                return i + 1;
            }
            suffix = vtok.substr( pos );
        }
        ++i;

        CadenceUnit unit = CadenceUnit::Iterations;
        const double value_in = value; ///< the number as written
        bool         unit_given = false;
        std::string  unit_text;        ///< the unit token as written
        const auto  applyUnit = [&]( const std::string& u ) -> bool {
            if ( u == "it" || u == "iter" || u == "iters" || u == "iteration" || u == "iterations" ) {
                unit = CadenceUnit::Iterations;
                unit_given = true; unit_text = u;
                return true;
            }
            double f_ps = 0.0;
            if ( u == "fs" )      f_ps = 1e-3;
            else if ( u == "ps" ) f_ps = 1.0;
            else if ( u == "ns" ) f_ps = 1e3;
            else if ( u == "us" ) f_ps = 1e6;
            else if ( u == "ms" ) f_ps = 1e9;
            else if ( u == "s" || u == "sec" || u == "second" || u == "seconds" ) f_ps = 1e12;
            if ( f_ps != 0.0 ) {
                value *= f_ps;
                unit = CadenceUnit::Picoseconds;
                unit_given = true; unit_text = u;
                return true;
            }
            if ( u == "walltime" || u == "wall" || u == "wallclock" ) {
                unit = CadenceUnit::Seconds;
                unit_given = true; unit_text = u;
                return true;
            }
            return false;
        };
        if ( !suffix.empty() ) {
            if ( !applyUnit( suffix ) ) {
                PHOENIX::print::warn( std::string( what ) + " every: unknown unit '" + suffix
                                      + "' in '" + argv[i - 1] + "'; ignored." );
                return i;
            }
        } else if ( i < end && !isBlockSeparator( argv[i] ) ) {
            const std::string utok = argv[i];
            if ( applyUnit( utok ) ) ++i;
        }
        bool wall_kw = false;
        if ( i < end && !isBlockSeparator( argv[i] ) ) {
            const std::string k = argv[i];
            if ( k == "walltime" || k == "wall" || k == "wallclock" ) {
                if ( unit == CadenceUnit::Picoseconds ) value /= 1e12;
                unit = CadenceUnit::Seconds;
                wall_kw = true;
                ++i;
            }
        }
        if ( unit_given && ( value != value_in || wall_kw || unit == CadenceUnit::Seconds ) ) {
            PHOENIX::print::info( "Unit conversion: " + std::string( what ) + " cadence = "
                                      + std::to_string( value_in ) + unit_text + "  ->  "
                                      + std::to_string( value ) + " " + cadenceUnitName( unit ),
                                  PHOENIX::print::Style::Secondary );
        }
        bool exact = false;
        while ( i < end && isBlockSeparator( argv[i] ) ) ++i;
        if ( i < end && !isBlockSeparator( argv[i] ) && std::string( argv[i] ) == "exactly" ) {
            exact = true;
            ++i;
        }
        bool once = false;
        while ( i < end && isBlockSeparator( argv[i] ) ) ++i;
        if ( i < end && !isBlockSeparator( argv[i] ) && std::string( argv[i] ) == "once" ) {
            once = true;
            ++i;
        }
        found = true;
        out = { value, unit, true };
        out.exact = exact;
        out.once = once;
        return i;
    };

    {
        int  time_blocks = 0;
        int  search = 0;
        while ( ( search = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "time" }, argc, argv, search, "--" ) ) != -1 ) {
            ++time_blocks;
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, search + 1 );
            int i = search + 1;
            bool any = false;
            bool canonical_end = false;
            while ( i < block_end ) {
                if ( isBlockSeparator( argv[i] ) ) { ++i; continue; }
                const std::string tok = argv[i];
                if ( tok == "end" || tok == "stop" ) {
                    if ( canonical_end ) throw std::runtime_error( "--time: give END only once per block (positional or end/stop)." );
                    if ( i + 1 >= block_end ) throw std::runtime_error( "--time " + tok + " needs a time value." );
                    t_max = parseQuantityArg( argv[i + 1], Units::Dim::Time, "--time end" );
                    canonical_end = true;
                    any = true;
                    i += 2;
                } else if ( tok == "step" ) {
                    if ( i + 1 >= block_end ) throw std::runtime_error( "--time step needs a time value." );
                    p.dt = parseQuantityArg( argv[i + 1], Units::Dim::Time, "--time step" );
                    do_overwrite_dt = false;
                    any = true;
                    i += 2;
                } else if ( tok == "at" ) {
                    if ( i + 3 >= block_end ) throw std::runtime_error( "--time at needs `<T> step <DT>`." );
                    const Type::real trig = parseQuantityArg( argv[i + 1], Units::Dim::Time, "--time at trigger" );
                    if ( std::string( argv[i + 2] ) != "step" )
                        throw std::runtime_error( "--time at <T> must be followed by `step <DT>`." );
                    const Type::real dtv = parseQuantityArg( argv[i + 3], Units::Dim::Time, "--time at step" );
                    dt_schedule.emplace_back( trig, dtv );
                    any = true;
                    i += 4;
                } else if ( tok == "start" ) {
                    throw std::runtime_error( "--time has no `start` clause: PHOENIX always begins at t = 0. "
                                              "Use --timeline ... offset to align a recording instead." );
                } else if ( !tok.empty() && tok[0] == '-' ) {
                    break;
                } else {
                    if ( canonical_end ) throw std::runtime_error( "--time: give END only once per block (positional or end/stop)." );
                    t_max = parseQuantityArg( tok, Units::Dim::Time, "--time END" );
                    canonical_end = true;
                    any = true;
                    ++i;
                }
            }
            if ( !any ) throw std::runtime_error( "--time needs an END, step or at clause." );
            search = block_end;
        }

        int ai = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "tmax", "tend" }, argc, argv, "--" );
        if ( ai != -1 && time_blocks == 0 ) {
            if ( ai + 1 < argc ) {
                t_max = parseQuantityArg( argv[ai + 1], Units::Dim::Time, "--tmax" );
                PHOENIX::print::warn( "--tmax is deprecated; use `--time <END>`." );
            }
        }
        ai = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "tstep", "dt" }, argc, argv, "--" );
        if ( ai != -1 && time_blocks == 0 ) {
            if ( ai + 1 < argc ) {
                p.dt = parseQuantityArg( argv[ai + 1], Units::Dim::Time, "--tstep" );
                do_overwrite_dt = false;
                PHOENIX::print::warn( "--tstep is deprecated; use `--time ... step <DT>`." );
            }
        }
        ai = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "dt-adaptive", "tstep-adaptive" }, argc, argv, "--" );
        if ( ai != -1 ) {
            int i = ai + 1;
            while ( i + 1 < argc && argv[i][0] != '-' ) {
                const Type::real trig = parseQuantityArg( argv[i], Units::Dim::Time, "dt-adaptive trigger" );
                const Type::real dtv  = parseQuantityArg( argv[i + 1], Units::Dim::Time, "dt-adaptive delta" );
                dt_schedule.emplace_back( trig, dtv );
                i += 2;
            }
            PHOENIX::print::warn( "--dt-adaptive is deprecated; use `--time at <T> step <DT>`." );
        }
        if ( !dt_schedule.empty() )
            std::sort( dt_schedule.begin(), dt_schedule.end(), []( const auto& a, const auto& b ) { return a.first < b.first; } );
    }

    if ( ( index = PHOENIX::CLIO::findInArgvLast( { "fileout-precision", "fileoutPrecision" }, argc, argv, "--" ) ) != -1 ) {
        if ( index + 1 < argc ) {
            filehandler.fileout_precision = (int)PHOENIX::CLIO::getNextInput( argv, argc, "fileoutPrecision", ++index );
            PHOENIX::print::warn( "--fileoutPrecision is deprecated; use `--output precision <n>`." );
        }
    }

    bool output_cadence_given = false; ///< whether `--output ... every` set the global cadence
    {
        output_schedule = OutputSchedule{};
        output_keys.clear();
        output_disabled = false;
        output_plan = OutputPlan{};
        output_cadence_explicit = false;

        auto add_keys = []( const std::string& tok, std::vector<std::string>& dst ) {
            std::string cur;
            for ( const char c : tok ) {
                if ( c == ',' || std::isspace( (unsigned char)c ) ) {
                    if ( !cur.empty() ) { dst.push_back( cur ); cur.clear(); }
                } else {
                    cur.push_back( c );
                }
            }
            if ( !cur.empty() ) dst.push_back( cur );
        };
        auto normalize_format = []( const std::string& raw ) -> std::string {
            PHOENIX::Output::MatrixFormat fmt;
            if ( !PHOENIX::Output::parseFormatToken( raw, fmt ) )
                throw std::runtime_error( "--output type: unknown format '" + raw + "' (expected npy, ash or txt)." );
            return PHOENIX::Output::extensionFor( fmt );
        };
        auto parse_precision = []( const std::string& raw ) -> int {
            char* end = nullptr;
            const long v = std::strtol( raw.c_str(), &end, 10 );
            if ( end == raw.c_str() || *end != '\0' || v < -1 || v > 1000000 )
                throw std::runtime_error( "--output precision: expected an integer >= -1, got '" + raw + "'." );
            return (int)v;
        };

        const std::vector<std::string> default_selection = { "mat", "scalar" };
        const auto off_cadence = [] { return Cadence{ 0.0, CadenceUnit::Seconds, false }; };
        const auto phase_rule = [&]( const std::string& w ) -> OutputRule* {
            if ( w == "initial" )  return &output_plan.initial;
            if ( w == "final" )    return &output_plan.final_rule;
            if ( w == "interval" ) return &output_plan.interval;
            if ( w == "matrices" ) return &output_plan.matrices;
            return nullptr;
        };
        const auto disable_channel = [&]( OutputChannel ch ) { output_schedule.set( ch, off_cadence() ); };
        const auto disable_phase = [&]( OutputRule& rule ) {
            output_plan.legacy = false;
            rule.configured = true;
            rule.enabled = false;
            if ( &rule == &output_plan.matrices ) do_output_history_matrix = false;
        };
        const auto disable_everything = [&] {
            output_disabled = true;
            output_keys = { "never" };
            do_output_history_matrix = false;
            output_plan.initial.configured = true;    output_plan.initial.enabled = false;
            output_plan.final_rule.configured = true; output_plan.final_rule.enabled = false;
            output_plan.interval.configured = false;
            output_plan.matrices.configured = false;
            for ( OutputChannel ch : { OutputChannel::Points, OutputChannel::Cuts, OutputChannel::Stats,
                                       OutputChannel::History, OutputChannel::Series } )
                disable_channel( ch );
        };

        int search = 0;
        for ( ;; ) {
            const int oi = PHOENIX::CLIO::findInArgv(
                std::vector<std::string>{ "output", "fileoutput", "FO" }, argc, argv, search, "--" );
            if ( oi == -1 ) break;
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, oi + 1 );
            int i = oi + 1;
            while ( i < block_end && isBlockSeparator( argv[i] ) ) ++i;
            if ( i >= block_end ) { search = block_end; continue; }

            const std::string first = argv[i];

            if ( first == "global" || first == "type" || first == "precision" ) {
                if ( first == "global" ) ++i;
                while ( i < block_end ) {
                    if ( isBlockSeparator( argv[i] ) ) { ++i; continue; }
                    const std::string kw = argv[i];
                    if ( kw == "type" ) {
                        ++i;
                        while ( i < block_end && isBlockSeparator( argv[i] ) ) ++i;
                        if ( i >= block_end ) throw std::runtime_error( "--output type needs a format (npy, ash, txt)." );
                        filehandler.outputFiletype = normalize_format( argv[i] );
                        filehandler.outputFiletypeExplicit = true;
                        ++i;
                    } else if ( kw == "precision" ) {
                        ++i;
                        while ( i < block_end && isBlockSeparator( argv[i] ) ) ++i;
                        if ( i >= block_end ) throw std::runtime_error( "--output precision needs an integer." );
                        filehandler.fileout_precision = parse_precision( argv[i] );
                        ++i;
                    } else {
                        throw std::runtime_error( "--output global accepts only `type` and `precision`; got '" + kw + "'." );
                    }
                }
                search = block_end;
                continue;
            }

            if ( first == "every" || ( !first.empty() && ( std::isdigit( (unsigned char)first[0] ) || first[0] == '.' ) ) )
                throw std::runtime_error( "--output has moved the cadence after WHAT. "
                                          "Use `--output <WHAT> every <X>` (e.g. `--output all every 5ps`)." );

            int last = block_end - 1;
            while ( last > i && isBlockSeparator( argv[last] ) ) --last;
            if ( first == "never" || ( last > i && std::string( argv[last] ) == "never" ) ) {
                std::vector<std::string> words;
                for ( int j = i; j < block_end; ++j ) {
                    if ( isBlockSeparator( argv[j] ) ) continue;
                    if ( std::string( argv[j] ) == "never" ) continue;
                    words.push_back( argv[j] );
                }
                if ( words.empty() ) {
                    disable_everything();
                } else {
                    const auto subtract = [&]( const std::vector<std::string>& names ) {
                        if ( output_keys.empty() ) output_keys = default_selection;
                        for ( const std::string& w : names ) {
                            auto it = std::find( output_keys.begin(), output_keys.end(), w );
                            if ( it != output_keys.end() ) { output_keys.erase( it ); }
                            else { output_keys.push_back( "not" ); output_keys.push_back( w ); }
                        }
                    };
                    OutputRule*   nrule  = phase_rule( words[0] );
                    OutputChannel nchan{};
                    const bool    is_ch  = parseOutputChannel( words[0], nchan );
                    if ( words.size() > 1 ) {
                        if ( nrule || is_ch )
                            throw std::runtime_error(
                                "--output " + words[0] + ": `never` must directly follow the output it "
                                "switches off, so give it its own clause (`--output " + words[0] +
                                " never`, or `--output stats never` for a channel). To exclude a single "
                                "matrix from an output, use `not`: `--output " + words[0] +
                                " all not <name>`." );
                        subtract( words );
                    } else if ( nrule ) {
                        disable_phase( *nrule );
                    } else if ( is_ch ) {
                        disable_channel( nchan );
                    } else {
                        subtract( words );
                    }
                }
                search = block_end;
                continue;
            }

            OutputRule* rule = nullptr;
            bool        is_channel = false;
            OutputChannel channel = OutputChannel::Gui;
            if ( first == "initial" ) {
                rule = &output_plan.initial; rule->configured = true; rule->enabled = true; output_plan.legacy = false; ++i;
            } else if ( first == "final" ) {
                rule = &output_plan.final_rule; rule->configured = true; rule->enabled = true; output_plan.legacy = false; ++i;
            } else if ( first == "interval" ) {
                rule = &output_plan.interval; rule->configured = true; rule->enabled = true; output_plan.legacy = false; ++i;
            } else if ( first == "matrices" ) {
                rule = &output_plan.matrices; rule->configured = true; rule->enabled = true; output_plan.legacy = false;
                do_output_history_matrix = true; ++i;
            } else if ( parseOutputChannel( first, channel ) ) {
                is_channel = true; ++i;
            }

            auto next_non_sep = [&]( int j ) {
                while ( j < block_end && isBlockSeparator( argv[j] ) ) ++j;
                return j;
            };
            auto read_int = [&]( const char* what ) -> int {
                i = next_non_sep( i );
                if ( i >= block_end ) throw std::runtime_error( std::string( "--output matrices " ) + what + " needs a value." );
                char* end = nullptr;
                const long v = std::strtol( argv[i], &end, 10 );
                if ( end == argv[i] || *end != '\0' || v < 0 )
                    throw std::runtime_error( std::string( "--output matrices " ) + what + " expects a non-negative integer." );
                ++i;
                return (int)v;
            };

            while ( i < block_end ) {
                if ( isBlockSeparator( argv[i] ) ) { ++i; continue; }
                const std::string tok = argv[i];

                if ( is_channel ) {
                    OutputChannel next_ch;
                    if ( parseOutputChannel( tok, next_ch ) ) { channel = next_ch; ++i; continue; }
                }
                if ( !rule && !is_channel ) {
                    OutputChannel possible;
                    if ( parseOutputChannel( tok, possible ) ) {
                        const int j = next_non_sep( i + 1 );
                        if ( j < block_end && std::string( argv[j] ) == "every" ) {
                            is_channel = true; channel = possible; ++i; continue;
                        }
                    }
                }

                if ( tok == "every" ) {
                    bool found = false; Cadence parsed{};
                    const int after = parseCadenceClause( i, block_end, "--output", found, parsed );
                    if ( !found ) throw std::runtime_error( "--output every needs a cadence." );
                    if ( is_channel ) output_schedule.set( channel, parsed );
                    else if ( rule == &output_plan.matrices ) {
                        rule->cadence = parsed;
                        output_schedule.set( OutputChannel::History, parsed );
                    } else if ( rule == &output_plan.interval ) {
                        rule->cadence = parsed;
                        output_schedule.set( OutputChannel::Series, parsed );
                    } else if ( rule ) {
                        rule->cadence = parsed;
                    } else {
                        output_schedule.global = parsed; output_cadence_given = true; output_cadence_explicit = true;
                    }
                    i = ( after <= i ) ? i + 1 : after;
                    continue;
                }
                if ( tok == "exactly" )
                    throw std::runtime_error( "--output `exactly` must follow an `every <X>` cadence." );

                if ( tok == "type" || tok == "precision" ) {
                    if ( is_channel )
                        throw std::runtime_error( "--output type/precision applies to matrix outputs, not a measurement channel." );
                    ++i;
                    i = next_non_sep( i );
                    if ( i >= block_end )
                        throw std::runtime_error( "--output " + tok + " needs a value." );
                    const std::string val = argv[i++];
                    if ( tok == "type" ) {
                        const std::string fmt = normalize_format( val );
                        if ( rule ) { rule->format = fmt; rule->format_set = true; }
                        else { output_plan.legacy_format = fmt; output_plan.legacy_format_set = true; }
                    } else {
                        const int p = parse_precision( val );
                        if ( rule ) { rule->precision = p; rule->precision_set = true; }
                        else { output_plan.legacy_precision = p; output_plan.legacy_precision_set = true; }
                    }
                    continue;
                }

                if ( rule == &output_plan.matrices ) {
                    if ( tok == "zone" ) {
                        ++i;
                        history_matrix_start_x = (Type::uint32)read_int( "zone start x" );
                        history_matrix_end_x   = (Type::uint32)read_int( "zone end x" );
                        history_matrix_start_y = (Type::uint32)read_int( "zone start y" );
                        history_matrix_end_y   = (Type::uint32)read_int( "zone end y" );
                        continue;
                    }
                    if ( tok == "interval" || tok == "downsample" ) {
                        ++i;
                        const int nx = read_int( tok == "interval" ? "interval" : "downsample x" );
                        int ny = nx;
                        const int j = next_non_sep( i );
                        if ( j < block_end && argv[j][0] != '-' ) {
                            char* end = nullptr;
                            const long v = std::strtol( argv[j], &end, 10 );
                            if ( end != argv[j] && *end == '\0' && v >= 0 ) { ny = (int)v; i = j + 1; }
                        }
                        history_matrix_output_increment_x = (Type::uint32)std::max( 1, nx );
                        history_matrix_output_increment_y = (Type::uint32)std::max( 1, ny );
                        history_matrix_output_increment = history_matrix_output_increment_x;
                        continue;
                    }
                    if ( tok == "time" || tok == "end" ) {
                        ++i;
                        i = next_non_sep( i );
                        if ( i >= block_end ) throw std::runtime_error( "--output matrices " + tok + " needs a time value." );
                        const Type::real v = parseQuantityArg( argv[i], Units::Dim::Time, ("--output matrices " + tok).c_str() );
                        if ( v < Type::real( 0 ) )
                            throw std::runtime_error( "--output matrices " + tok + " must be >= 0." );
                        if ( tok == "time" ) output_history_start_time = v;
                        else                  output_history_end_time = v;
                        ++i;
                        continue;
                    }
                    if ( tok == "batch" ) {
                        ++i;
                        i = next_non_sep( i );
                        if ( i >= block_end ) throw std::runtime_error( "--output matrices batch needs a name." );
                        output_plan.batch = argv[i++];
                        continue;
                    }
                }

                if ( rule == &output_plan.interval && tok == "matrices" ) { ++i; continue; }

                if ( is_channel )
                    throw std::runtime_error( "--output channel '" + tok + "' is not a channel keyword; use `every <X>` after a channel." );

                if ( tok == "never" )
                    throw std::runtime_error( "--output `never` must be the last token of its clause "
                                              "(`--output <WHAT> never`, or `never` alone)." );

                if ( tok == "not" ) {
                    std::vector<std::string>& dst = rule ? rule->keys : output_keys;
                    if ( dst.empty() ) dst = default_selection;
                }

                if ( rule ) add_keys( tok, rule->keys );
                else        add_keys( tok, output_keys );
                ++i;
            }
            search = block_end;
        }

        if ( output_keys.empty() )
            output_keys = { "mat", "scalar" };
        Cadence phase_default{ (Type::real)std::max( 0.01, (double)t_max / 50.0 ), CadenceUnit::Picoseconds, true };
        phase_default.exact = true;
        if ( output_plan.interval.configured && output_plan.interval.enabled &&
             !output_schedule.isOverridden( OutputChannel::Series ) )
            output_schedule.set( OutputChannel::Series, phase_default );
        if ( output_plan.matrices.configured && output_plan.matrices.enabled &&
             !output_schedule.isOverridden( OutputChannel::History ) )
            output_schedule.set( OutputChannel::History, phase_default );
        if ( output_plan.interval.configured && output_plan.interval.enabled )
            output_plan.interval.cadence = output_schedule.effective( OutputChannel::Series );
    }

    {
        const int fi = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "fft" }, argc, argv, "--" );
        if ( fi != -1 ) {
            fft_cadence = { 1.0, CadenceUnit::Iterations, true };
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, fi + 1 );
            bool have_cadence = false;
            Cadence parsed{};
            parseCadenceClause( fi + 1, block_end, "--fft", have_cadence, parsed );
            if ( have_cadence ) fft_cadence = parsed;
        }
    }

    if ( precision == DSL::PrecisionCeiling::FP64 ) {
        if ( const auto* backend_info = BackendRegistry::find( backend );
             backend_info && !backend_info->supports_fp64 ) {
            throw std::runtime_error( "Backend '" + backend + "' does not support double precision (fp64). "
                                      "Re-run with --precision fp32 (or lower) to use this backend." );
        }
#ifdef PHOENIX_BACKEND_VULKAN
        if ( backend == "vulkan" ) {
            if ( const std::string reason = PHOENIX::VK::refuseFp64Message( cuda_device, {} ); !reason.empty() ) {
                throw std::runtime_error( reason + " Re-run with --precision fp32 (or lower) to use this device." );
            }
        }
#endif
    }

    p.subgrids_columns = 0;
    p.subgrids_rows = 0;
    bool solver_tol_given = false;
    {
        const int solver_idx = PHOENIX::CLIO::findInArgvLast( "--solver", argc, argv );

        const auto is_value_token = []( const char* t ) {
            const std::string s( t ? t : "" );
            return !s.empty() && s[0] != '-' && s.find_first_not_of( " \t" ) != std::string::npos;
        };

        const auto parse_count = []( const char* t, const char* what, Type::uint32& out ) {
            const std::string s( t ? t : "" );
            std::size_t consumed = 0;
            try {
                const long long v = std::stoll( s, &consumed );
                if ( consumed == s.size() && !s.empty() && v >= 0 ) {
                    out = Type::uint32( v );
                    return true;
                }
            } catch ( const std::exception& ) {
            }
            PHOENIX::print::warn( std::string( "--solver " ) + what + ": expected a non-negative integer, got '" + s + "'; ignored." );
            return false;
        };
        const auto pair_ok = [&]( int k, const char* what, Type::uint32& c, Type::uint32& r ) {
            if ( k + 2 >= argc || !is_value_token( argv[k + 1] ) || !is_value_token( argv[k + 2] ) ) {
                PHOENIX::print::warn( std::string( "--solver " ) + what + " needs two values; ignored." );
                return false;
            }
            const bool ok_c = parse_count( argv[k + 1], what, c );
            const bool ok_r = parse_count( argv[k + 2], what, r );
            return ok_c && ok_r;
        };

        if ( solver_idx != -1 ) {
            execution_mode        = ExecutionMode::Fused;
            execution_mode_explicit = false;
            use_adaptive_timestep = false;

            if ( solver_idx + 1 < argc && is_value_token( argv[solver_idx + 1] ) )
                iterator = argv[solver_idx + 1];
            else
                PHOENIX::print::warn( "--solver given without a scheme; keeping '" + iterator + "'." );

            for ( int k = solver_idx + 2; k < argc && is_value_token( argv[k] ); ++k ) {
                const std::string kw = argv[k];
                if ( kw == "adaptive" ) {
                    use_adaptive_timestep = true;
                } else if ( kw == "tol" ) {
                    if ( k + 1 < argc && is_value_token( argv[k + 1] ) ) {
                        bool parsed = true;
                        try {
                            tolerance = (Type::real)std::stod( argv[k + 1] );
                        } catch ( const std::exception& ) {
                            parsed = false;
                            PHOENIX::print::warn( std::string( "--solver tol: expected a number, got '" ) + argv[k + 1] + "'; ignored." );
                        }
                        if ( parsed ) {
                            solver_tol_given     = true;
                            use_adaptive_timestep = true;
                        }
                        ++k;
                    } else {
                        PHOENIX::print::warn( "--solver tol needs a value; ignored." );
                    }
                } else if ( kw == "min" ) {
                    if ( k + 1 < argc && is_value_token( argv[k + 1] ) ) {
                        dt_min = parseQuantityArg( argv[k + 1], Units::Dim::Time, "solver minimum dt" );
                        use_adaptive_timestep = true;
                        ++k;
                    } else {
                        PHOENIX::print::warn( "--solver min needs a time value; ignored." );
                    }
                } else if ( kw == "max" ) {
                    if ( k + 1 < argc && is_value_token( argv[k + 1] ) ) {
                        dt_max = parseQuantityArg( argv[k + 1], Units::Dim::Time, "solver maximum dt" );
                        use_adaptive_timestep = true;
                        ++k;
                    } else {
                        PHOENIX::print::warn( "--solver max needs a time value; ignored." );
                    }
                } else if ( kw == "blocksize" ) {
                    Type::uint32 v = block_size;
                    if ( k + 1 < argc && is_value_token( argv[k + 1] ) && parse_count( argv[k + 1], "blocksize", v ) ) {
                        block_size         = v;
                        block_size_explicit = true;
                        ++k;
                    }
                } else if ( kw == "subgrid" ) {
                    Type::uint32 c = 0, r = 0;
                    if ( pair_ok( k, "subgrid", c, r ) ) {
                        p.subgrids_columns = c;
                        p.subgrids_rows    = r;
                        subgrids_explicit  = true;
                        k += 2;
                    }
                } else if ( kw == "tile" ) {
                    Type::uint32 c = 0, r = 0;
                    if ( pair_ok( k, "tile", c, r ) ) {
                        fused_tile_c       = c;
                        fused_tile_r       = r;
                        fused_tile_explicit = true;
                        k += 2;
                    }
                } else if ( kw == "nobatch" ) {
                    batch_mode     = BatchMode::Off;
                    batch_explicit = true;
                } else if ( kw == "hamilton" ) {
                    if ( k + 1 < argc && is_value_token( argv[k + 1] ) ) {
                        const std::string canonical = PHOENIX::DSL::canonicalHamiltonianStencil( argv[k + 1] );
                        if ( canonical.empty() ) {
                            PHOENIX::print::warn( std::string( "--solver hamilton: expected 5cell | 9cell | 9cell4th, got '" ) +
                                                  argv[k + 1] + "'; ignored." );
                        } else {
                            hamilton_stencil          = canonical;
                            hamilton_stencil_explicit = true;
                            ++k;
                        }
                    } else {
                        PHOENIX::print::warn( "--solver hamilton needs a stencil name (5cell | 9cell | 9cell4th); ignored." );
                    }
                } else if ( kw == "batch" ) {
                    if ( k + 1 >= argc || !is_value_token( argv[k + 1] ) ) {
                        PHOENIX::print::warn( "--solver batch needs <N> | auto | nobatch; ignored." );
                    } else {
                        const std::string arg = argv[k + 1];
                        if ( arg == "auto" ) {
                            batch_mode     = BatchMode::Auto;
                            batch_explicit = true;
                            ++k;
                        } else if ( arg == "nobatch" || arg == "off" ) {
                            batch_mode     = BatchMode::Off;
                            batch_explicit = true;
                            ++k;
                        } else {
                            Type::uint32 v = 0;
                            if ( parse_count( argv[k + 1], "batch", v ) ) {
                                batch_mode     = ( v == 0 ) ? BatchMode::Off : BatchMode::Fixed;
                                batch_steps    = v;
                                batch_explicit = true;
                                ++k;
                            }
                        }
                    }
                } else {
                    ExecutionMode mode;
                    if ( parseExecutionMode( kw, mode ) ) {
                        execution_mode = mode;
                        execution_mode_explicit = true;
                    } else
                        PHOENIX::print::warn( "Unknown --solver keyword '" + kw + "'; ignored." );
                }
            }

            if ( fused_tile_explicit && execution_mode == ExecutionMode::Sequential ) {
                PHOENIX::print::warn( "--solver tile is only used by fused/auto execution; ignoring it for the sequential path." );
                fused_tile_explicit = false;
            }

            std::string log = "Solver: " + iterator + " (" + executionModeName( execution_mode );
            if ( use_adaptive_timestep ) log += ", adaptive";
            if ( solver_tol_given )      log += ", tol " + PHOENIX::CLIO::to_str( tolerance );
            if ( block_size_explicit )   log += ", blocksize " + std::to_string( block_size );
            if ( subgrids_explicit )     log += ", subgrid " + std::to_string( p.subgrids_columns ) + "x" + std::to_string( p.subgrids_rows );
            if ( fused_tile_explicit )   log += ", tile " + std::to_string( fused_tile_c ) + "x" + std::to_string( fused_tile_r );
            if ( hamilton_stencil_explicit ) log += ", hamilton " + hamilton_stencil;
            if ( batch_explicit ) {
                log += ", batch ";
                log += ( batch_mode == BatchMode::Off ) ? std::string( "off" )
                     : ( batch_mode == BatchMode::Auto ) ? std::string( "auto" )
                                                         : std::to_string( batch_steps );
            }
            log += ")";
            PHOENIX::print::info( log );
        }
    }

    if ( use_adaptive_timestep ) {
        PHOENIX::print::info( "Adaptive timestep enabled (tolerance "
                              + PHOENIX::CLIO::to_str( tolerance )
                              + ( solver_tol_given ? "" : " [default; pass --solver <scheme> adaptive tol <t> to change]" ) + ")" );
    }

    if ( ( index = PHOENIX::CLIO::findInArgvLast( { "L", "gridlength", "xmax" }, argc, argv, "--" ) ) != -1 ) {
        ++index;
        const bool have_x = index < argc && argv[index][0] != '-';
        if ( have_x ) p.L_x = parseQuantityArg( argv[index], Units::Dim::Length, "L_x" );
        ++index;
        if ( index < argc && argv[index][0] != '-' ) p.L_y = parseQuantityArg( argv[index], Units::Dim::Length, "L_y" );
        else if ( have_x ) p.L_y = p.L_x;
    }

    if ( ( index = PHOENIX::CLIO::findInArgvLast( { "N", "gridsize" }, argc, argv, "--" ) ) != -1 ) {
        ++index;
        const bool have_x = index < argc && argv[index][0] != '-';
        if ( have_x ) p.N_c = (int)PHOENIX::CLIO::getNextInput( argv, argc, "N_c", index );
        if ( index < argc && argv[index][0] != '-' ) p.N_r = (int)PHOENIX::CLIO::getNextInput( argv, argc, "N_r", index );
        else if ( have_x ) p.N_r = p.N_c;
    }
    disableRender = true;
#ifdef SFML_RENDER
    if ( PHOENIX::CLIO::findInArgv( "-nosfml", argc, argv ) == -1 and PHOENIX::CLIO::findInArgv( "-norender", argc, argv ) == -1
         and PHOENIX::CLIO::findInArgv( "-headless", argc, argv ) == -1 )
        disableRender = false;
#endif

    if ( ( index = PHOENIX::CLIO::findInArgvLast( { "initRandom", "iR" }, argc, argv, "--" ) ) != -1 ) {
        randomly_initialize_system = true;
        ++index;
        if ( index < argc && std::string( argv[index] )[0] != '-' ) {
            random_system_amplitude = PHOENIX::CLIO::getNextInput( argv, argc, "random_system_amplitude", index );
        } else {
            PHOENIX::print::warn( "--initRandom needs an amplitude; using 1.0." );
            random_system_amplitude = 1.0;
        }
        random_seed = std::random_device{}();

        const auto parse_uint = []( const std::string& s, unsigned long& out ) {
            if ( s.empty() ) return false;
            char*       end = nullptr;
            const unsigned long v = std::strtoul( s.c_str(), &end, 10 );
            if ( !end || *end != '\0' ) return false;
            out = v;
            return true;
        };
        while ( index < argc ) {
            const std::string tok = argv[index] ? argv[index] : "";
            if ( tok.empty() || tok[0] == '-' ) break;
            if ( tok == "random" ) {
                ++index;
                continue;
            }
            unsigned long seed_value = 0;
            if ( parse_uint( tok, seed_value ) ) {
                random_seed = (Type::uint32)seed_value;
                PHOENIX::print::info( "Overwritten random seed to " + std::to_string( random_seed ) );
                ++index;
                continue;
            }
            if ( tok == "uniform" || tok == "flat" || tok == "gauss" || tok == "gaussian" ||
                 tok == "perlin" || tok == "correlated" ) {
                init_noise_type = ( tok == "gaussian" ) ? "gauss"
                                : ( tok == "correlated" || tok == "perlin" ) ? "perlin"
                                : ( tok == "flat" ) ? "uniform" : tok;
                ++index;
                continue;
            }
            if ( tok == "corr" ) {
                if ( index + 1 < argc && argv[index + 1] && argv[index + 1][0] != '-' ) {
                    init_noise_correlation_length =
                        parseQuantityArg( argv[index + 1], Units::Dim::Length, "initRandom correlation length" );
                    index += 2;
                } else {
                    PHOENIX::print::warn( "--initRandom corr needs a length; ignored." );
                    ++index;
                }
                continue;
            }
            PHOENIX::print::warn( "--initRandom: unknown token '" + tok + "'; ignored." );
            ++index;
        }
        if ( init_noise_type == "perlin" )
            PHOENIX::print::info( "Initial state: correlated noise (correlation length "
                                  + PHOENIX::CLIO::to_str( init_noise_correlation_length ) + ")" );
    }

    if ( ( index = PHOENIX::CLIO::findInArgvLast( "--noise", argc, argv ) ) != -1 ) {
        ++index;
        if ( index < argc && argv[index] && argv[index][0] != '-' ) {
            const std::string t = argv[index++];
            if ( t == "gauss" || t == "random" || t == "perlin" )
                noise_type = t;
            else
                PHOENIX::print::warn( "Unknown noise type '" + t + "' (expected gauss, random or perlin); keeping '" + noise_type + "'." );
        } else {
            PHOENIX::print::warn( "--noise needs a type (gauss|random|perlin); ignored." );
        }
        while ( index < argc && argv[index] && argv[index][0] != '-' ) {
            const std::string kw = argv[index];
            if ( kw == "corr" ) {
                if ( index + 1 < argc && argv[index + 1] && argv[index + 1][0] != '-' ) {
                    noise_correlation_length = parseQuantityArg( argv[index + 1], Units::Dim::Length, "noise correlation length" );
                    index += 2;
                } else {
                    PHOENIX::print::warn( "--noise corr needs a length; ignored." );
                    ++index;
                }
            } else if ( kw == "engine" ) {
                if ( index + 1 < argc && argv[index + 1] && argv[index + 1][0] != '-' ) {
                    const std::string e = argv[index + 1];
                    const auto& available = BackendRegistry::rngEnginesFor( backend );
                    bool known = false;
                    for ( const char* engine : available )
                        if ( e == engine ) {
                            rng_engine = e;
                            known = true;
                            break;
                        }
                    if ( !known )
                        PHOENIX::print::warn( "Noise engine '" + e + "' is not available on backend '" + backend +
                                              "'; keeping '" + rng_engine + "'." );
                    index += 2;
                } else {
                    PHOENIX::print::warn( "--noise engine needs a name; ignored." );
                    ++index;
                }
            } else {
                PHOENIX::print::warn( "Unknown --noise keyword '" + kw + "'; ignored." );
                ++index;
            }
        }
    }


    if ( ( index = PHOENIX::CLIO::findInArgvLast( { "imagTime" }, argc, argv, "--" ) ) != -1 ) {
        ++index;
        if ( index < argc && std::string( argv[index] )[0] != '-' ) {
            use_imaginary_time = true;
            imag_time_amplitude = PHOENIX::CLIO::getNextInput( argv, argc, "imag_time", index );
        } else {
            use_imaginary_time = false;
            PHOENIX::print::warn( "--imagTime requires an amplitude (e.g. `--imagTime 1`); the flag is ignored." );
        }
    }

    if ( !output_plan.matrices.configured || !output_plan.matrices.enabled ) {
        history_matrix_output_increment = 1u;
        history_matrix_output_increment_x = 1u;
        history_matrix_output_increment_y = 1u;
        history_matrix_start_x = 0;
        history_matrix_start_y = 0;
        history_matrix_end_x = p.N_c;
        history_matrix_end_y = p.N_r;
        do_output_history_matrix = false;
        output_history_start_time = 0.0;
    } else {
        if ( history_matrix_end_x == 0 ) history_matrix_end_x = p.N_c;
        if ( history_matrix_end_y == 0 ) history_matrix_end_y = p.N_r;
        if ( history_matrix_output_increment_x == 0 ) history_matrix_output_increment_x = 1u;
        if ( history_matrix_output_increment_y == 0 ) history_matrix_output_increment_y = 1u;
        history_matrix_output_increment = history_matrix_output_increment_x;
        do_output_history_matrix = true;
    }
    if ( !output_plan.matrices.configured && output_plan.matrices.enabled &&
         ( index = PHOENIX::CLIO::findInArgvLast( { "historyMatrix", "hM", "hm" }, argc, argv, "--" ) ) != -1 ) {
        PHOENIX::print::warn( "--historyMatrix is deprecated; use `--output matrices ...`." );
        do_output_history_matrix = true;
        if ( !output_schedule.isOverridden( OutputChannel::History ) ) {
            Cadence legacy_history{ (Type::real)std::max( 0.01, (double)t_max / 50.0 ), CadenceUnit::Picoseconds, true };
            legacy_history.exact = true;
            output_schedule.set( OutputChannel::History, legacy_history );
        }
        if ( ++index < argc ) {
            const std::string first = argv[index];
            if ( std::isdigit( (unsigned char)first[0] ) ) {
                history_matrix_start_x = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_start_x", index );
                history_matrix_end_x = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_end_x", index );
                history_matrix_start_y = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_start_y", index );
                history_matrix_end_y = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_end_y", index );
                history_matrix_output_increment = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_output_increment", index );
                history_matrix_output_increment_x = history_matrix_output_increment;
                history_matrix_output_increment_y = history_matrix_output_increment;
            } else {
                const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, index );
                while ( index < block_end ) {
                    const std::string kw = argv[index];
                    if ( kw == "zone" ) {
                        ++index;
                        history_matrix_start_x = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_start_x", index );
                        history_matrix_end_x = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_end_x", index );
                        history_matrix_start_y = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_start_y", index );
                        history_matrix_end_y = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_end_y", index );
                    } else if ( kw == "interval" ) {
                        ++index;
                        history_matrix_output_increment = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_output_increment", index );
                history_matrix_output_increment_x = history_matrix_output_increment;
                history_matrix_output_increment_y = history_matrix_output_increment;
                    } else if ( kw == "time" ) {
                        ++index;
                        output_history_start_time = parseQuantityArg( argv[index], Units::Dim::Time, "history start time" );
                        ++index;
                    } else if ( kw == "end" ) {
                        ++index;
                        output_history_end_time = parseQuantityArg( argv[index], Units::Dim::Time, "history end time" );
                        ++index;
                    } else if ( kw == "batch" ) {
                        ++index;
                        output_plan.batch = argv[index];
                        ++index;
                    } else if ( isBlockSeparator( argv[index] ) ) {
                        ++index;
                    } else {
                        output_plan.matrices.configured = true;
                        appendSelectionToken( output_plan.matrices.keys, kw );
                        ++index;
                    }
                }
            }
        }
    }

    p.boundary_x = BoundarySpec{};
    p.boundary_y = BoundarySpec{};
    if ( ( index = PHOENIX::CLIO::findInArgvLast( "--boundary", argc, argv ) ) != -1 ) {
        std::vector<BoundarySpec> specs;
        const auto parseSpec = [&]( int& at ) -> BoundarySpec {
            BoundarySpec s;
            const std::string kind = std::string( argv[at] );
            if ( kind == "periodic" ) {
                s.kind = BoundaryKind::Periodic;
                ++at;
            } else if ( kind == "zero" ) {
                s.kind = BoundaryKind::Zero;
                ++at;
            } else if ( kind == "absorber" ) {
                s.kind = BoundaryKind::Absorber;
                ++at;
                if ( at >= argc || std::string( argv[at] )[0] == '-' ) {
                    throw std::runtime_error( "--boundary absorber needs a coefficient in [0, 1] (e.g. `--boundary absorber 0.5 zero`)." );
                }
                char* endp = nullptr;
                const Type::real c = (Type::real)std::strtod( argv[at], &endp );
                if ( endp == argv[at] || *endp != '\0' || !std::isfinite( (double)c ) )
                    throw std::runtime_error( "--boundary absorber coefficient '" + std::string( argv[at] ) + "' is not a number in [0, 1]." );
                if ( c < 0.0 || c > 1.0 )
                    throw std::runtime_error( "--boundary absorber coefficient must be in [0, 1], got " + std::to_string( (double)c ) + "." );
                s.absorber = c;
                ++at;
            } else {
                throw std::runtime_error( "Unknown boundary condition '" + kind + "' (expected zero, periodic, or absorber <coefficient>)." );
            }
            return s;
        };
        ++index;
        while ( index < argc && specs.size() < 2 ) {
            if ( isBlockSeparator( argv[index] ) ) { ++index; continue; }
            if ( std::string( argv[index] )[0] == '-' ) break;
            specs.push_back( parseSpec( index ) );
        }
        if ( specs.empty() )
            throw std::runtime_error( "--boundary needs at least one condition (zero, periodic, or absorber <coefficient>)." );
        p.boundary_x = specs[0];
        p.boundary_y = specs.size() > 1 ? specs[1] : specs[0];
    }
    p.periodic_boundary_x = p.boundary_x.isPeriodic();
    p.periodic_boundary_y = p.boundary_y.isPeriodic();

    p.t = 0.0;

    buildEnvelopeRegistry( argc, argv );
    parseEnvelopeSlots( argc, argv );

    auto envNonempty = [&]( const std::string& n ) {
        const Envelope* e = envelopeSlot( n );
        return e && e->size() > 0;
    };
    bool fft_mask_configured = false;
    for ( const System::MatrixDecl& m : System::activeDocument().matrices )
        if ( m.fft_mask && envNonempty( *m.fft_mask ) ) { fft_mask_configured = true; break; }
    if ( fft_mask_configured && !fftScheduled() )
        PHOENIX::print::warn( "An FFT filter mask is configured but `--fft` was not given; the FFT filter is disabled. Add e.g. `--fft every 10 it`." );
    {
        analysis_observables.clear();
        for ( const System::ObservableDecl& o : System::activeDocument().observables ) {
            PHOENIX::Analysis::ObservableSpec s;
            s.name       = o.name;
            s.reducer    = o.reducer;
            s.expression = o.expression;
            s.key        = o.key;
            s.every      = o.every;
            analysis_observables.push_back( std::move( s ) );
        }
        if ( !analysis_observables.empty() ) {
            analysis_requested = true;
            PHOENIX::print::info( "Observables: " + std::to_string( analysis_observables.size() )
                                  + " declared by system '" + System::activeDocument().name + "'" );
        }
    }
    {
        int search = 0;
        for ( ;; ) {
            const int flag_idx = PHOENIX::CLIO::findInArgv(
                std::vector<std::string>{ "trackPoint", "track-point" },
                argc, argv, search, "--" );
            if ( flag_idx == -1 ) break;
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
            PHOENIX::Analysis::PointTrackSpec spec;
            int i = flag_idx + 1;
            auto is_kw = []( const char* t ) {
                const std::string s( t ? t : "" );
                return s == "tagname" || s == "fft" || s == "window" || s == "comp" ||
                       s == "peak" || s == "maxtracks" || s == "tol" || s == "gap" || s == "out";
            };
            if ( i < block_end && !is_kw( argv[i] ) ) spec.matrix = argv[i++];
            int pos_count = 0;
            while ( i < block_end && !is_kw( argv[i] ) &&
                    !isBlockSeparator( argv[i] ) && std::isdigit( (unsigned char)argv[i][0] ) ) {
                if ( pos_count == 0 )      spec.col = std::atoi( argv[i] );
                else if ( pos_count == 1 ) spec.row = std::atoi( argv[i] );
                i++;
                pos_count++;
            }
            for ( ; i < block_end; ) {
                const int before = i;
                if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tagname", spec.tag, "trackPoint" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "window", spec.hist_window, "trackPoint" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "comp", spec.comp, "trackPoint" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "peak", spec.peak_threshold, "trackPoint" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "maxtracks", spec.max_tracks, "trackPoint" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tol", spec.track_tolerance, "trackPoint" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "gap", spec.max_gap, "trackPoint" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "out", spec.out_suffix, "trackPoint" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "fft", spec.enable_fft ) ) continue;
                if ( i == before ) { i++; }
            }
            if ( spec.matrix.empty() ) {
                PHOENIX::print::warn( "--trackPoint requires a matrix name" );
            } else {
                if ( spec.tag.empty() )
                    spec.tag = "point" + std::to_string( analysis_point_tracks.size() + 1 );
                analysis_point_tracks.push_back( std::move( spec ) );
                analysis_requested = true;
            }
            search = flag_idx + 1;
        }

        search = 0;
        for ( ;; ) {
            const int flag_idx = PHOENIX::CLIO::findInArgv(
                std::vector<std::string>{ "trackCut", "track-cut", "kymograph" },
                argc, argv, search, "--" );
            if ( flag_idx == -1 ) break;
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
            PHOENIX::Analysis::CutTrackSpec spec;
            int i = flag_idx + 1;
            auto is_kw = []( const char* t ) {
                const std::string s( t ? t : "" );
                return s == "tagname" || s == "sfft" || s == "tfft" || s == "window" ||
                       s == "comp" || s == "track" || s == "out";
            };
            if ( i < block_end && !is_kw( argv[i] ) ) spec.matrix = argv[i++];
            if ( i < block_end && !is_kw( argv[i] ) && !isBlockSeparator( argv[i] ) ) {
                const std::string ax = argv[i++];
                if      ( ax == "x" || ax == "X" || ax == "0" || ax == "col" ) spec.slice_axis = 0;
                else if ( ax == "y" || ax == "Y" || ax == "1" || ax == "row" ) spec.slice_axis = 1;
            }
            if ( i < block_end && !is_kw( argv[i] ) && !isBlockSeparator( argv[i] ) &&
                 std::isdigit( (unsigned char)argv[i][0] ) )
                spec.slice_index = std::atoi( argv[i++] );
            for ( ; i < block_end; ) {
                const int before = i;
                if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tagname", spec.tag, "trackCut" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "window", spec.hist_window, "trackCut" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "comp", spec.comp, "trackCut" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "out", spec.out_suffix, "trackCut" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "sfft", spec.enable_sfft ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tfft", spec.enable_tfft ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "track", spec.track_argmax ) ) continue;
                if ( i == before ) { i++; }
            }
            if ( spec.matrix.empty() ) {
                PHOENIX::print::warn( "--trackCut requires a matrix name" );
            } else {
                if ( spec.tag.empty() )
                    spec.tag = "cut" + std::to_string( analysis_cut_tracks.size() + 1 );
                analysis_cut_tracks.push_back( std::move( spec ) );
                analysis_requested = true;
            }
            search = flag_idx + 1;
        }

        search = 0;
        for ( ;; ) {
            const int flag_idx = PHOENIX::CLIO::findInArgv(
                std::vector<std::string>{ "matrixStats", "matrix-stats", "stats" },
                argc, argv, search, "--" );
            if ( flag_idx == -1 ) break;
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
            PHOENIX::Analysis::MatrixStatsSpec spec;
            int i = flag_idx + 1;
            auto is_kw = []( const char* t ) {
                const std::string s( t ? t : "" );
                return s == "tagname" || s == "every" || s == "out";
            };
            if ( i < block_end && !is_kw( argv[i] ) ) spec.matrix = argv[i++];
            for ( ; i < block_end; ) {
                const int before = i;
                if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tagname", spec.tag, "matrixStats" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "every", spec.every, "matrixStats" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "out", spec.out_suffix, "matrixStats" ) ) continue;
                if ( i == before ) { i++; }
            }
            if ( spec.matrix.empty() ) {
                PHOENIX::print::warn( "--matrixStats requires a matrix name" );
            } else {
                if ( spec.tag.empty() )
                    spec.tag = "stats" + std::to_string( analysis_matrix_stats.size() + 1 );
                analysis_matrix_stats.push_back( std::move( spec ) );
                analysis_requested = true;
            }
            search = flag_idx + 1;
        }
    }

    {
        int search = 0;
        for ( ;; ) {
            const int flag_idx = PHOENIX::CLIO::findInArgv(
                std::vector<std::string>{ "trackTopology", "track-topology" }, argc, argv, search, "--" );
            if ( flag_idx == -1 ) break;
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
            PHOENIX::Analysis::TopologyTrackSpec spec;
            int i = flag_idx + 1;
            auto is_kw = []( const char* t ) {
                const std::string s( t ? t : "" );
                return s == "tagname" || s == "center" || s == "radius" || s == "min_radius" ||
                       s == "threshold" || s == "dip" || s == "localmin" || s == "min_size" ||
                       s == "comp" || s == "every" || s == "out";
            };
            if ( i < block_end && !is_kw( argv[i] ) ) spec.matrix = argv[i++];
            for ( ; i < block_end; ) {
                const int before = i;
                if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tagname", spec.tag, "trackTopology" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "radius", spec.radius, "trackTopology" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "min_radius", spec.min_radius, "trackTopology" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "threshold", spec.threshold, "trackTopology" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "dip", spec.min_dip, "trackTopology" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "min_size", spec.min_size, "trackTopology" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "comp", spec.comp, "trackTopology" ) ) continue;
                if ( std::string( argv[i] ) == "localmin" && i + 1 < block_end ) {
                    const std::string v = argv[i + 1];
                    spec.core_local_min = ( v == "on" || v == "1" || v == "true" || v == "yes" );
                    i += 2;
                    continue;
                }
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "every", spec.every, "trackTopology" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "out", spec.out_suffix, "trackTopology" ) ) continue;
                if ( std::string( argv[i] ) == "center" && i + 2 < block_end ) {
                    spec.center_x = std::atof( argv[i + 1] );
                    spec.center_y = std::atof( argv[i + 2] );
                    i += 3;
                    continue;
                }
                if ( i == before ) { i++; }
            }
            if ( spec.matrix.empty() ) {
                PHOENIX::print::warn( "--trackTopology requires a matrix name" );
            } else {
                if ( spec.tag.empty() )
                    spec.tag = "topology" + std::to_string( analysis_topology_tracks.size() + 1 );
                analysis_topology_tracks.push_back( std::move( spec ) );
                analysis_requested = true;
            }
            search = flag_idx + 1;
        }
    }

    {
        int search = 0;
        for ( ;; ) {
            const int flag_idx = PHOENIX::CLIO::findInArgv(
                std::vector<std::string>{ "trackMode", "track-mode" }, argc, argv, search, "--" );
            if ( flag_idx == -1 ) break;
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
            PHOENIX::Analysis::ModeTrackSpec spec;
            int i = flag_idx + 1;
            auto is_kw = []( const char* t ) {
                const std::string s( t ? t : "" );
                return s == "reference" || s == "tagname" || s == "comp" || s == "every" || s == "out";
            };
            if ( i < block_end && !is_kw( argv[i] ) ) spec.matrix = argv[i++];
            for ( ; i < block_end; ) {
                const int before = i;
                if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "reference", spec.reference_file, "trackMode" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tagname", spec.tag, "trackMode" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "comp", spec.comp, "trackMode" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "every", spec.every, "trackMode" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "out", spec.out_suffix, "trackMode" ) ) continue;
                if ( i == before ) { i++; }
            }
            if ( spec.matrix.empty() || spec.reference_file.empty() ) {
                PHOENIX::print::warn( "--trackMode requires <matrix> reference <file>" );
            } else {
                if ( spec.tag.empty() )
                    spec.tag = "mode" + std::to_string( analysis_mode_tracks.size() + 1 );
                analysis_mode_tracks.push_back( std::move( spec ) );
                analysis_requested = true;
            }
            search = flag_idx + 1;
        }
    }

    if ( analysis_requested && !output_cadence_given ) {
        if ( !analysis_matrix_stats.empty() || !analysis_observables.empty()
             || !analysis_topology_tracks.empty() || !analysis_mode_tracks.empty() )
            ensureAnalysisChannel( OutputChannel::Stats );
        if ( !analysis_point_tracks.empty() ) ensureAnalysisChannel( OutputChannel::Points );
        if ( !analysis_cut_tracks.empty() )   ensureAnalysisChannel( OutputChannel::Cuts );
    }

    {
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


    if ( PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "-debug", "--debug" }, argc, argv ) != -1 )
        throw std::runtime_error(
            "Flag '--debug' has moved: use '--jit debug [kernels [<glob>]] [path <dir>] [stdout] [cuda]'." );

    {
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

    {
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

    {
        int flag_idx = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "-filehandler", "--filehandler" }, argc, argv );
        if ( flag_idx != -1 ) {
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
            int threads = -1;
            std::string lru_text;
            for ( int i = flag_idx + 1; i < block_end; ) {
                const int before = i;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "threads", threads, "filehandler" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "lru", lru_text, "filehandler" ) ) continue;
                if ( i == before ) {
                    PHOENIX::print::warn( "Unknown --filehandler keyword '" + std::string( argv[i] ) + "' ignored" );
                    i++;
                }
            }

            if ( threads >= 1 ) {
                filehandler.setReadThreadCount( (std::size_t)threads );
            } else if ( threads != -1 ) {
                PHOENIX::print::warn( "--filehandler threads must be >= 1 — using 2" );
            }
            if ( !lru_text.empty() ) {
                const size_t bytes = parseSizeBytes( lru_text );
                if ( bytes > 0 ) {
                    filehandler.setMatrixCacheLimit( bytes );
                } else {
                    PHOENIX::print::warn( "Invalid --filehandler lru value '" + lru_text + "' — using default 2 GB" );
                }
            }

            PHOENIX::print::info( "FileHandler read pool: threads=" + std::to_string( filehandler.readThreadCount() ) +
                                 "  cache-limit=" + std::to_string( filehandler.matrixCacheLimit() / ( 1024ull * 1024 ) ) + " MB" );
        }
    }

    {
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

    {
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

    bool timeline_offset_given = false;
    if ( ( index = PHOENIX::CLIO::findInArgvLast( "--timeline", argc, argv ) ) != -1 ) {
        timeline_filepath = PHOENIX::CLIO::getNextStringInput( argv, argc, "timeline", ++index );
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, index );
        int i = index;
        while ( i < block_end ) {
            if ( isBlockSeparator( argv[i] ) ) { ++i; continue; }
            const std::string tok = argv[i];
            if ( tok == "offset" ) {
                if ( i + 1 >= block_end ) throw std::runtime_error( "--timeline offset needs a time value." );
                timeline.time_offset = parseQuantityArg( argv[i + 1], Units::Dim::Time, "--timeline offset" );
                timeline_offset_override = timeline.time_offset;
                timeline_offset_override_set = true;
                timeline_offset_given = true;
                i += 2;
            } else if ( !tok.empty() && tok[0] == '-' ) {
                break;
            } else {
                throw std::runtime_error( "--timeline: unexpected token '" + tok
                                          + "'. Use `--timeline <FILE> [offset <OFFSET>]`." );
            }
        }
    }
    if ( !timeline_offset_given && ( index = PHOENIX::CLIO::findInArgvLast( "--timeline-offset", argc, argv ) ) != -1 ) {
        timeline.time_offset = parseQuantityArg( argv[index + 1], Units::Dim::Time, "--timeline-offset" );
        timeline_offset_override = timeline.time_offset;
        timeline_offset_override_set = true;
        PHOENIX::print::warn( "--timeline-offset is deprecated; use `--timeline <FILE> offset <OFFSET>`." );
    }

#if defined(PHOENIX_BACKEND_CUDA) && defined(PHOENIX_BACKEND_VULKAN)
    if ( !backend_explicit && backend == "cuda" && !PHOENIX::CUDA::runtimeAvailable() ) {
        PHOENIX::print::warn( "CUDA runtime not found; using the Vulkan backend." );
        backend = "vulkan";
    }
#endif

    printCapabilities();


}

void PHOENIX::SystemParameters::buildDtScheduleFromEnvelopes() {
    auto process = [&]( const PHOENIX::Envelope& env ) {
        using AdsMode = PHOENIX::Envelope::AdsMode;
        using Temporal = PHOENIX::Envelope::Temporal;
        for ( int i = 0; i < env.size(); i++ ) {
            if ( env.ads_mode[i] == AdsMode::None ) continue;
            bool any = false;
            for ( int j = 0; j < (int)env.temporal.size(); j++ ) {
                if ( ( j < (int)env.temporal_term.size() ? env.temporal_term[j] : 0 ) != i ) continue;
                any = true;
                PHOENIX::Type::real ads_dt;
                if ( env.ads_mode[i] == AdsMode::Auto ) {
                    if ( ( env.temporal[j] & Temporal::Constant ) || env.sigma[j] <= 0 ) {
                        PHOENIX::print::warn( "ads=auto: skipping component with Constant or zero-sigma temporal" );
                        continue;
                    }
                    ads_dt = env.sigma[j] / 10.0;
                } else {
                    ads_dt = env.ads_value[i];
                }
                if ( env.temporal[j] & Temporal::Constant ) {
                    dt_schedule.emplace_back( 0.0, ads_dt );
                } else {
                    PHOENIX::Type::real t_start = std::max<PHOENIX::Type::real>( 0.0, env.t0[j] - 5.0 * env.sigma[j] );
                    PHOENIX::Type::real t_end   = env.t0[j] + 5.0 * env.sigma[j];
                    dt_schedule.emplace_back( t_start, ads_dt );
                    dt_schedule.emplace_back( t_end, base_dt );
                }
            }
            if ( !any ) {
                PHOENIX::Type::real ads_dt = env.ads_mode[i] == AdsMode::Auto ? 0.0 : env.ads_value[i];
                dt_schedule.emplace_back( 0.0, ads_dt );
            }
        }
    };
    for ( const System::EnvelopeSlot& slot : envelope_registry.slots() )
        if ( slot.envelope ) process( *slot.envelope );
    if ( !dt_schedule.empty() ) {
        std::sort( dt_schedule.begin(), dt_schedule.end(),
                   []( const auto& a, const auto& b ) { return a.first != b.first ? a.first < b.first : a.second < b.second; } );

        const auto nearly_equal = []( PHOENIX::Type::real a, PHOENIX::Type::real b ) {
            const PHOENIX::Type::real scale = std::max<PHOENIX::Type::real>( { PHOENIX::Type::real( 1 ), std::fabs( a ), std::fabs( b ) } );
            return std::fabs( a - b ) <= PHOENIX::Type::real( 1e-12 ) * scale;
        };
        dt_schedule.erase( std::unique( dt_schedule.begin(), dt_schedule.end(),
                                        [&]( const auto& a, const auto& b ) { return nearly_equal( a.first, b.first ) && nearly_equal( a.second, b.second ); } ),
                           dt_schedule.end() );

        PHOENIX::print::info( "Final dt schedule has " + std::to_string( dt_schedule.size() ) + " entries" );
    }
}

void PHOENIX::SystemParameters::ensureAnalysisChannel( OutputChannel ch ) {
    const Cadence& g = output_schedule.global;
    const bool wall_default = g.enabled && g.unit == CadenceUnit::Seconds && g.value == Type::real( 0.5 );
    if ( !wall_default || output_schedule.isOverridden( ch ) ) return;
    const double span = std::max<double>( (double)t_max, 1e-3 );
    output_schedule.set( ch, Cadence{ (Type::real)( span / 200.0 ), CadenceUnit::Picoseconds, true } );
}

std::string PHOENIX::SystemParameters::toRunstring() const {
    std::ostringstream ss;
    constexpr int prec = std::numeric_limits<Type::real>::max_digits10;
    ss << std::setprecision( prec );

    ss << "--N " << p.N_c << " " << p.N_r << "\n";
    ss << "--L " << p.L_x << " " << p.L_y << "\n";

    ss << "--time " << t_max;
    if ( !do_overwrite_dt )
        ss << " step " << base_dt;
    for ( const auto& [t, dt] : dt_schedule )
        ss << " at " << t << " step " << dt;
    ss << "\n";
    if ( fftScheduled() ) {
        ss << "--fft every " << fft_cadence.value << cadenceUnitName( fft_cadence.unit );
        if ( fft_cadence.exact ) ss << " exactly";
        if ( fft_cadence.once ) ss << " once";
        ss << "\n";
    }
    if ( iterator != "RK4" || execution_mode != ExecutionMode::Sequential || use_adaptive_timestep
         || block_size_explicit || subgrids_explicit || fused_tile_explicit || batch_explicit
         || hamilton_stencil_explicit ) {
        ss << "--solver " << iterator;
        if ( execution_mode != ExecutionMode::Sequential )
            ss << " " << executionModeName( execution_mode );
        if ( use_adaptive_timestep ) {
            ss << " adaptive tol " << tolerance << " min " << dt_min << " max " << dt_max;
        }
        if ( block_size_explicit )
            ss << " blocksize " << block_size;
        if ( subgrids_explicit )
            ss << " subgrid " << p.subgrids_columns << " " << p.subgrids_rows;
        if ( fused_tile_explicit )
            ss << " tile " << fused_tile_c << " " << fused_tile_r;
        if ( batch_explicit )
            ss << " batch " << ( batch_mode == BatchMode::Off ? std::string( "nobatch" )
                                : batch_mode == BatchMode::Auto ? std::string( "auto" )
                                                                : std::to_string( batch_steps ) );
        if ( hamilton_stencil_explicit )
            ss << " hamilton " << hamilton_stencil;
        ss << "\n";
    }
    if ( backend != BackendRegistry::defaultBackend().name )
        ss << "--backend " << backend << "\n";

    if ( precision != DSL::PrecisionCeiling::FP32 )
        ss << "--precision " << DSL::precisionCeilingName( precision ) << "\n";
    if ( cuda_device != 0 )
        ss << "--gpu " << cuda_device << "\n";
    if ( omp_max_threads != defaultOmpThreads() )
        ss << "--threads " << omp_max_threads << "\n";
    if ( bake_parameters )
        ss << "-bake\n";

    ss << toSystemRunstring();

    if ( noise_type != "gauss" || noise_correlation_length != Type::real( 1 ) || rng_engine != "philox" ) {
        ss << "--noise " << noise_type;
        if ( noise_correlation_length != Type::real( 1 ) )
            ss << " corr " << noise_correlation_length;
        if ( rng_engine != "philox" )
            ss << " engine " << rng_engine;
        ss << "\n";
    }
    if ( use_imaginary_time && imag_time_amplitude != 0 )
        ss << "--imagTime " << imag_time_amplitude << "\n";

    if ( filehandler.workspacePath != "data/" )
        ss << "--path " << PHOENIX::CLIO::quoteArg( filehandler.workspacePath ) << "\n";
    if ( !filehandler.outputName.empty() )
        ss << "--name " << PHOENIX::CLIO::quoteArg( filehandler.outputName ) << "\n";
    if ( filehandler.outputFiletypeExplicit )
        ss << "--output type " << filehandler.outputFiletype << "\n";
    if ( filehandler.fileout_precision != -1 )
        ss << "--output precision " << filehandler.fileout_precision << "\n";
    auto append_rule_fmt = [&]( const OutputRule& r ) {
        if ( r.format_set ) ss << " type " << r.format;
        if ( r.precision_set ) ss << " precision " << r.precision;
    };
    if ( output_disabled ) {
        ss << "--output never\n";
    } else {
        if ( output_plan.initial.configured ) {
            if ( !output_plan.initial.enabled ) {
                ss << "--output initial never\n";
            } else {
                ss << "--output initial";
                if ( output_plan.initial.hasKeys() ) ss << " " << joinComma( output_plan.initial.keys );
                append_rule_fmt( output_plan.initial );
                ss << "\n";
            }
        }
        if ( output_plan.interval.configured ) {
            if ( !output_plan.interval.enabled ) {
                ss << "--output interval never\n";
            } else {
                const Cadence& ic = output_schedule.effective( OutputChannel::Series );
                ss << "--output interval every " << ic.value << cadenceUnitName( ic.unit );
                if ( ic.exact ) ss << " exactly";
                if ( output_plan.interval.hasKeys() ) ss << " " << joinComma( output_plan.interval.keys );
                append_rule_fmt( output_plan.interval );
                ss << "\n";
            }
        }
        if ( output_plan.final_rule.configured ) {
            if ( !output_plan.final_rule.enabled ) {
                ss << "--output final never\n";
            } else {
                ss << "--output final";
                if ( output_plan.final_rule.hasKeys() ) ss << " " << joinComma( output_plan.final_rule.keys );
                append_rule_fmt( output_plan.final_rule );
                ss << "\n";
            }
        }
    }
    if ( !output_disabled )
    {
        const bool keys_default = ( joinComma( output_keys ) == "mat,scalar" );
        const Cadence& g = output_schedule.global;
        const bool cadence_default = g.enabled &&
                                     g.unit == CadenceUnit::Seconds &&
                                     g.value == 0.5 &&
                                     !g.exact;
        const bool legacy_fmt = output_plan.legacy_format_set || output_plan.legacy_precision_set;
        if ( !output_keys.empty() && ( !keys_default || !cadence_default || legacy_fmt ) ) {
            ss << "--output ";
            if ( !keys_default ) ss << joinComma( output_keys ) << " ";
            else                 ss << "mat,scalar ";
            ss << "every " << g.value << cadenceUnitName( g.unit );
            if ( g.exact ) ss << " exactly";
            if ( output_plan.legacy_format_set ) ss << " type " << output_plan.legacy_format;
            if ( output_plan.legacy_precision_set ) ss << " precision " << output_plan.legacy_precision;
            ss << "\n";
        }
        for ( int c = 0; c < kOutputChannelCount; ++c ) {
            const auto ch = static_cast<OutputChannel>( c );
            if ( !output_schedule.isOverridden( ch ) ) continue;
            if ( ch == OutputChannel::Series && output_plan.interval.configured ) continue;
            if ( ch == OutputChannel::History && ( output_plan.matrices.configured || do_output_history_matrix ) ) continue;
            const Cadence& cad = output_schedule.effective( ch );
            if ( !cad.enabled ) {
                ss << "--output " << outputChannelName( ch ) << " never\n";
                continue;
            }
            ss << "--output " << outputChannelName( ch ) << " every " << cad.value
               << cadenceUnitName( cad.unit );
            if ( cad.exact ) ss << " exactly";
            ss << "\n";
        }
    }

    if ( !output_disabled && do_output_history_matrix ) {
        std::string hline = "--output matrices";
        const Cadence& hc = output_schedule.effective( OutputChannel::History );
        hline += " every " + PHOENIX::CLIO::to_str( hc.value ) + cadenceUnitName( hc.unit );
        if ( hc.exact ) hline += " exactly";
        const Type::uint32 inc_x = history_matrix_output_increment_x == 0 ? 1u : history_matrix_output_increment_x;
        const Type::uint32 inc_y = history_matrix_output_increment_y == 0 ? 1u : history_matrix_output_increment_y;
        if ( history_matrix_start_x != 0 || history_matrix_end_x != p.N_c ||
             history_matrix_start_y != 0 || history_matrix_end_y != p.N_r )
            hline += " zone " + std::to_string( history_matrix_start_x ) + " " + std::to_string( history_matrix_end_x )
                   + " " + std::to_string( history_matrix_start_y ) + " " + std::to_string( history_matrix_end_y );
        if ( inc_x != 1u || inc_y != 1u ) {
            hline += " downsample " + std::to_string( inc_x );
            if ( inc_x != inc_y ) hline += " " + std::to_string( inc_y );
        }
        if ( output_history_start_time > 0.0 )
            hline += " time " + PHOENIX::CLIO::to_str( output_history_start_time );
        if ( output_history_end_time > 0.0 )
            hline += " end " + PHOENIX::CLIO::to_str( output_history_end_time );
        if ( !output_plan.batch.empty() )
            hline += " batch " + output_plan.batch;
        if ( output_plan.matrices.hasKeys() )
            hline += " " + joinComma( output_plan.matrices.keys );
        if ( output_plan.matrices.format_set ) hline += " type " + output_plan.matrices.format;
        if ( output_plan.matrices.precision_set ) hline += " precision " + std::to_string( output_plan.matrices.precision );
        ss << hline << "\n";
    }

    if ( p.boundary_x.kind == p.boundary_y.kind && p.boundary_x.absorber == p.boundary_y.absorber ) {
        ss << "--boundary " << formatBoundarySpec( p.boundary_x ) << "\n";
    } else {
        ss << "--boundary " << formatBoundarySpec( p.boundary_x ) << " "
           << formatBoundarySpec( p.boundary_y ) << "\n";
    }

    if ( random_seed != 0 )
        ss << "--seed " << random_seed << "\n";
    if ( randomly_initialize_system ) {
        ss << "--initRandom " << random_system_amplitude << " " << random_seed;
        if ( init_noise_type != "uniform" )
            ss << " " << init_noise_type;
        if ( init_noise_type == "perlin" && init_noise_correlation_length != Type::real( 1 ) )
            ss << " corr " << init_noise_correlation_length;
        ss << "\n";
    }

    for ( const System::EnvelopeSlot& s : envelope_registry.slots() ) {
        if ( !s.envelope || s.envelope->size() == 0 ) continue;
        ss << s.envelope->toRunstring( s.name, true );
    }

    for ( const auto& spec : analysis_point_tracks ) {
        ss << "--trackPoint " << spec.matrix << " " << spec.col << " " << spec.row
           << " tagname " << ( spec.tag.empty() ? spec.out_suffix : spec.tag )
           << ( spec.enable_fft ? " fft" : "" )
           << " window " << spec.hist_window
           << " comp " << spec.comp
           << " peak " << spec.peak_threshold
           << " maxtracks " << spec.max_tracks
           << " tol " << spec.track_tolerance
           << " gap " << spec.max_gap
           << " out " << spec.out_suffix << "\n";
    }
    for ( const auto& spec : analysis_cut_tracks ) {
        ss << "--trackCut " << spec.matrix << " " << ( spec.slice_axis == 0 ? "x" : "y" ) << " "
           << spec.slice_index
           << " tagname " << ( spec.tag.empty() ? spec.out_suffix : spec.tag )
           << ( spec.enable_sfft ? " sfft" : "" )
           << ( spec.enable_tfft ? " tfft" : "" )
           << " window " << spec.hist_window
           << " comp " << spec.comp
           << ( spec.track_argmax ? " track" : "" )
           << " out " << spec.out_suffix << "\n";
    }
    for ( const auto& spec : analysis_matrix_stats ) {
        ss << "--matrixStats " << spec.matrix
           << " tagname " << ( spec.tag.empty() ? spec.out_suffix : spec.tag )
           << " every " << spec.every
           << " out " << spec.out_suffix << "\n";
    }
    for ( const auto& spec : analysis_topology_tracks ) {
        ss << "--trackTopology " << spec.matrix
           << " tagname " << ( spec.tag.empty() ? spec.out_suffix : spec.tag )
           << " center " << spec.center_x << " " << spec.center_y
           << " radius " << spec.radius
           << " min_radius " << spec.min_radius
           << " threshold " << spec.threshold
           << " dip " << spec.min_dip
           << " min_size " << spec.min_size
           << " comp " << spec.comp
           << ( spec.core_local_min ? "" : " localmin off" )
           << " every " << spec.every
           << " out " << spec.out_suffix << "\n";
    }
    for ( const auto& spec : analysis_mode_tracks ) {
        ss << "--trackMode " << spec.matrix
           << " reference " << PHOENIX::CLIO::quoteArg( spec.reference_file )
           << " tagname " << ( spec.tag.empty() ? spec.out_suffix : spec.tag )
           << " comp " << spec.comp
           << " every " << spec.every
           << " out " << spec.out_suffix << "\n";
    }

    {
        const JitConfig def{};
        std::ostringstream kw;
        kw << std::setprecision( prec );
        if ( jit.stall == JitConfig::Stall::Always ) {
            kw << " stall";
        } else if ( jit.stall == JitConfig::Stall::After ) {
            if ( jit.stall_for > Type::real( 0 ) )
                kw << " stallfor " << jit.stall_for;
            else
                kw << " stall";
        }
        if ( jit.always_recompile ) kw << " alwaysrecompile";
        if ( !jit.cache_dir.empty() ) kw << " cache " << PHOENIX::CLIO::quoteArg( jit.cache_dir );
        if ( jit.no_cache ) kw << " nocache";
        if ( !jit.prewarm ) kw << " noprewarm";
        if ( jit.workers != def.workers ) kw << " workers " << jit.workers;
        if ( jit.verbose ) kw << " verbose";
        if ( jit.debug.dump_kernels ) {
            kw << " debug";
            if ( !jit.debug.filter.empty() ) kw << " " << jit.debug.filter;
            if ( jit.debug.to_stdout ) kw << " stdout";
            if ( jit.debug.dump_cuda ) kw << " cuda";
            if ( jit.debug.dump_asm ) kw << " asm";
            if ( !jit.debug.path.empty() ) kw << " path " << PHOENIX::CLIO::quoteArg( jit.debug.path );
        }
        if ( !kw.str().empty() )
            ss << "--jit" << kw.str() << "\n";
    }

    {
        const AutotuneConfig def{};
        const bool non_default = autotune.enabled || autotune.force || !autotune.path.empty() ||
                                 autotune.block_sizes != def.block_sizes ||
                                 autotune.warmup != def.warmup || autotune.reps != def.reps;
        if ( non_default ) {
            std::ostringstream kw;
            if ( autotune.force ) kw << " force";
            if ( !autotune.enabled ) kw << " off";
            if ( autotune.warmup != def.warmup ) kw << " warmup " << autotune.warmup;
            if ( autotune.reps != def.reps ) kw << " reps " << autotune.reps;
            if ( !autotune.path.empty() ) kw << " path " << PHOENIX::CLIO::quoteArg( autotune.path );
            if ( autotune.block_sizes != def.block_sizes ) {
                kw << " blocks";
                for ( const auto b : autotune.block_sizes )
                    kw << " " << b;
            }
            ss << "--autotune" << kw.str() << "\n";
        }
    }

    if ( !timeline_filepath.empty() ) {
        ss << "--timeline " << PHOENIX::CLIO::quoteArg( timeline_filepath );
        if ( timeline.time_offset != Type::real( 0 ) )
            ss << " offset " << timeline.time_offset;
        ss << "\n";
    }

    return ss.str();
}

int PHOENIX::runstringRoundtripTest( const SystemParameters& system ) {
    const std::string a = system.toRunstring();

    PHOENIX::print::info( "--------------------------- Runstring Round Trip (A) -----------------------------", PHOENIX::print::Style::Bold );
    PHOENIX::print::raw( a );

    std::vector<std::string> tokens;
    tokens.push_back( "phoenix" );
    for ( auto& t : PHOENIX::CLIO::tokenizeRunstring( a ) ) tokens.push_back( std::move( t ) );
    std::vector<char*> argv;
    argv.reserve( tokens.size() );
    for ( auto& t : tokens ) argv.push_back( t.data() );

    SystemParameters reparsed( (int)argv.size(), argv.data() );
    const std::string b = reparsed.toRunstring();

    PHOENIX::print::info( "--------------------------- Runstring Round Trip (B) -----------------------------", PHOENIX::print::Style::Bold );
    PHOENIX::print::raw( b );

    const auto split = []( const std::string& s ) {
        std::vector<std::string> out;
        std::istringstream iss( s );
        std::string line;
        while ( std::getline( iss, line ) ) out.push_back( line );
        return out;
    };
    const auto la = split( a );
    const auto lb = split( b );

    std::vector<std::string> diffs;
    for ( size_t i = 0; i < std::max( la.size(), lb.size() ); i++ ) {
        const std::string x = i < la.size() ? la[i] : std::string( "<missing>" );
        const std::string y = i < lb.size() ? lb[i] : std::string( "<missing>" );
        if ( x != y )
            diffs.push_back( "line " + std::to_string( i + 1 ) + ":  A: '" + x + "'  B: '" + y + "'" );
    }

    if ( diffs.empty() ) {
        PHOENIX::print::success( "Runstring round trip PASS (" + std::to_string( la.size() ) + " lines, A == B)", PHOENIX::print::Style::ColorText );
        return 0;
    }
    PHOENIX::print::error( "Runstring round trip FAIL: " + std::to_string( diffs.size() ) + " differing line(s)", PHOENIX::print::Style::ColorText );
    for ( const auto& d : diffs )
        PHOENIX::print::error( d );
    return 1;
}
