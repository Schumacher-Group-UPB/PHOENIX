#include <memory>
#include <algorithm>
#include <cctype>
#include <ranges>
#include <random>
#include <sstream>
#include <limits>
#include "system/system_parameters.hpp"
#include "system/parameter_registry.hpp"
#include "system/filehandler.hpp"
#include "misc/commandline_io.hpp"
#include "misc/escape_sequences.hpp"
#include "system/envelope.hpp"
#include "backend/backend.hpp"
#ifdef PHOENIX_BACKEND_VULKAN
    #include "backend/vulkan/vk_capabilities.hpp"
#endif
#include "omp.h"

namespace {

// readConfigFromFile() flattens a config file into argv and appends a bare " "
// token after every line, as a line separator. That token is not dash-prefixed,
// so keywordBlockEnd() does not stop at it: a keyword block written on its own
// config line (--jit / --autotune / --debug, as emitted by toRunstring()) always
// ends with one. The keyword loops skip it instead of reporting it as an unknown
// keyword — and, for --debug, instead of mistaking it for the `kernels` filter.
bool isBlockSeparator( const char* token ) {
    const std::string t( token ? token : "" );
    return t.find_first_not_of( " \t" ) == std::string::npos;
}

// Parses a size like "1073741824", "1g", "512mb", "10kb" (case-insensitive) into
// bytes. Returns 0 for an unknown suffix so the caller can fall back.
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
    else if ( !suf.empty() && suf != "b" )    return 0; // unknown suffix
    return (size_t)( val * mult );
}

} // namespace

void PHOENIX::SystemParameters::init( int argc, char** argv ) {
    // Initialize system
    int index = 0;

    started_without_args = ( argc <= 1 );

    // Defaults that CLI parsing may override (see applyParametersFromArgv below).
    use_twin_mode = false;
    iterator = "RK4";
    use_adaptive_timestep = false;
    imag_time_amplitude = 0.0;
    random_seed = 0;
    omp_max_threads = 4;
#ifdef _OPENMP
    omp_set_num_threads( omp_max_threads );
#endif

    if ( ( index = PHOENIX::CLIO::findInArgv( "-tetm", argc, argv ) ) != -1 )
        use_twin_mode = true;

    if ( PHOENIX::CLIO::findInArgv( "--test-backend-migration", argc, argv ) != -1 )
        test_backend_migration = true;

    // Registry-driven single-value/flag parsing: the same ParameterRegistry table
    // drives CLI startup, the GUI, config load, and timeline replay (DRY). Only
    // multi-value args (--N, --L, --rkvdt, --historyMatrix, ...) and flags with
    // side effects remain as dedicated blocks below.
    ParameterRegistry::applyParametersFromArgv( *this, argc, argv, /*include_restart_required=*/true );

    // Capability-based precision refusal: a backend without fp64 support cannot
    // run at an fp64 device ceiling (D-5/D-39). Runtime decision: the ceiling
    // is --precision; an explicit fp64 request on such a backend is refused,
    // lower ceilings demote on the device side instead.
    if ( precision == DSL::PrecisionCeiling::FP64 ) {
        if ( const auto* backend_info = BackendRegistry::find( backend );
             backend_info && !backend_info->supports_fp64 ) {
            std::cout << PHOENIX::CLIO::prettyPrint( "Backend '" + backend + "' does not support double precision (fp64).", PHOENIX::CLIO::Control::FullError ) << std::endl;
            std::cout << PHOENIX::CLIO::prettyPrint( "Re-run with --precision fp32 (or lower) to use this backend.", PHOENIX::CLIO::Control::FullError ) << std::endl;
            exit( 1 );
        }
#ifdef PHOENIX_BACKEND_VULKAN
        // Second stage of the same refusal, one level down: the registry says
        // what the BACKEND can express, this says what the DEVICE can execute.
        // Only Vulkan needs it — every CUDA device PHOENIX supports has fp64.
        if ( backend == "vulkan" ) {
            // cuda_device is the --gpu index, which selects the Vulkan device too.
            if ( const std::string reason = PHOENIX::VK::refuseFp64Message( cuda_device, {} ); !reason.empty() ) {
                std::cout << PHOENIX::CLIO::prettyPrint( reason, PHOENIX::CLIO::Control::FullError ) << std::endl;
                std::cout << PHOENIX::CLIO::prettyPrint( "Re-run with --precision fp32 (or lower) to use this device.", PHOENIX::CLIO::Control::FullError ) << std::endl;
                exit( 1 );
            }
        }
#endif
    }

    // -ssfm is a convenience alias for --iterator SSFM; --iterator wins if both given.
    if ( PHOENIX::CLIO::findInArgv( "-ssfm", argc, argv ) != -1 &&
         PHOENIX::CLIO::findInArgv( "--iterator", argc, argv ) == -1 )
        iterator = "SSFM";

    // --tstep additionally disables the magic-timestep overwrite in calculateAuto().
    if ( ( index = PHOENIX::CLIO::findInArgv( { "tstep", "dt" }, argc, argv, 0, "--" ) ) != -1 ) {
        do_overwrite_dt = false;
        std::cout << PHOENIX::CLIO::prettyPrint( "Overwritten (initial) dt to " + PHOENIX::CLIO::to_str( p.dt ), PHOENIX::CLIO::Control::Warning ) << std::endl;
    }

    if ( use_adaptive_timestep )
        std::cout << PHOENIX::CLIO::prettyPrint( "Adaptive timestep enabled", PHOENIX::CLIO::Control::Info ) << std::endl;

    // Grid geometry
    if ( ( index = PHOENIX::CLIO::findInArgv( { "L", "gridlength", "xmax" }, argc, argv, 0, "--" ) ) != -1 ) {
        p.L_x = PHOENIX::CLIO::getNextInput( argv, argc, "L", ++index );
        p.L_y = PHOENIX::CLIO::getNextInput( argv, argc, "L", index );
    }

    // Numerik
    if ( ( index = PHOENIX::CLIO::findInArgv( { "N", "gridsize" }, argc, argv, 0, "--" ) ) != -1 ) {
        p.N_c = (int)PHOENIX::CLIO::getNextInput( argv, argc, "N_c", ++index );
        p.N_r = (int)PHOENIX::CLIO::getNextInput( argv, argc, "N_r", index );
    }
    p.subgrids_columns = 0;
    p.subgrids_rows = 0;
    if ( ( index = PHOENIX::CLIO::findInArgv( { "subgrids", "sg" }, argc, argv, 0, "--" ) ) != -1 ) {
        p.subgrids_columns = (int)PHOENIX::CLIO::getNextInput( argv, argc, "subgrids_columns", ++index );
        p.subgrids_rows = (int)PHOENIX::CLIO::getNextInput( argv, argc, "subgrids_rows", index );
        subgrids_explicit = true; // manual override: the autotuner must not change the layout
    }

    // We can also disable to SFML renderer by using the --nosfml flag.
    disableRender = true;
#ifdef SFML_RENDER
    if ( PHOENIX::CLIO::findInArgv( "-nosfml", argc, argv ) == -1 and PHOENIX::CLIO::findInArgv( "-norender", argc, argv ) == -1 )
        disableRender = false;
#endif

    if ( ( index = PHOENIX::CLIO::findInArgv( { "dt-adaptive", "tstep-adaptive" }, argc, argv, 0, "--" ) ) != -1 ) {
        index++;
        while ( index + 1 < argc && argv[index][0] != '-' ) {
            std::string t_str  = argv[index++];
            std::string dt_str = argv[index++];
            // Strip optional "ps" suffix
            auto strip_ps = []( std::string& s ) { if ( s.size() >= 2 && s.substr( s.size() - 2 ) == "ps" ) s.erase( s.size() - 2 ); };
            strip_ps( t_str ); strip_ps( dt_str );
            dt_schedule.emplace_back( std::stod( t_str ), std::stod( dt_str ) );
        }
        std::sort( dt_schedule.begin(), dt_schedule.end(), []( const auto& a, const auto& b ) { return a.first < b.first; } );
        std::cout << PHOENIX::CLIO::prettyPrint( "Loaded dt schedule with " + std::to_string( dt_schedule.size() ) + " entries", PHOENIX::CLIO::Control::Info ) << std::endl;
    }
    if ( ( index = PHOENIX::CLIO::findInArgv( "--rkvdt", argc, argv ) ) != -1 ) {
        dt_min = PHOENIX::CLIO::getNextInput( argv, argc, "dt_min", ++index );
        dt_max = PHOENIX::CLIO::getNextInput( argv, argc, "dt_max", index );
    }

    if ( ( index = PHOENIX::CLIO::findInArgv( { "initRandom", "iR" }, argc, argv, 0, "--" ) ) != -1 ) {
        randomly_initialize_system = true;
        random_system_amplitude = PHOENIX::CLIO::getNextInput( argv, argc, "random_system_amplitude", ++index );
        random_seed = std::random_device{}();
        auto str_seed = PHOENIX::CLIO::getNextStringInput( argv, argc, "random_seed", index );
        if ( str_seed != "random" ) {
            random_seed = (Type::uint32)std::stod( str_seed );
            std::cout << PHOENIX::CLIO::prettyPrint( "Overwritten random seed to " + std::to_string( random_seed ), PHOENIX::CLIO::Control::Info ) << std::endl;
        }
    }

    // --dw AMP [TYPE] [CORRLEN]: stochastic amplitude plus an optional noise
    // distribution keyword (random | gauss | perlin) and, for perlin, an
    // optional correlation length in physical units. Multi-value, so parsed
    // here (the registry skips it; the GUI edits the same members directly).
    if ( ( index = PHOENIX::CLIO::findInArgv( { "dw" }, argc, argv, 0, "--" ) ) != -1 && index + 1 < argc ) {
        try {
            p.stochastic_amplitude = (Type::real)std::stod( argv[++index] );
        } catch ( const std::exception& ) {}
        if ( index + 1 < argc ) {
            const std::string type = argv[index + 1];
            if ( type == "random" || type == "gauss" || type == "perlin" ) {
                noise_type = type;
                ++index;
                if ( type == "perlin" && index + 1 < argc ) {
                    try {
                        noise_correlation_length = (Type::real)std::stod( argv[index + 1] );
                        ++index;
                    } catch ( const std::exception& ) {}
                }
            }
        }
    }

    if ( ( index = PHOENIX::CLIO::findInArgv( { "fileout-precision", "fileoutPrecision" }, argc, argv, 0, "--" ) ) != -1 )
        filehandler.fileout_precision = (int)PHOENIX::CLIO::getNextInput( argv, argc, "fileout_precision", ++index );

    history_matrix_output_increment = 1u;
    history_matrix_start_x = 0;
    history_matrix_start_y = 0;
    history_matrix_end_x = p.N_c;
    history_matrix_end_y = p.N_r;
    do_output_history_matrix = false;
    output_history_matrix_every = 1;
    output_history_start_time = 0.0;
    output_history_end_time = 0.0;
    history_interval_ps = 0.0;
    if ( ( index = PHOENIX::CLIO::findInArgv( { "historyMatrix", "hM" }, argc, argv, 0, "--" ) ) != -1 ) {
        history_matrix_start_x = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_start_x", ++index );
        history_matrix_end_x = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_end_x", index );
        history_matrix_start_y = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_start_y", index );
        history_matrix_end_y = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_end_y", index );
        history_matrix_output_increment = (Type::uint32)PHOENIX::CLIO::getNextInput( argv, argc, "history_matrix_output_increment", index );
        do_output_history_matrix = true;
    }
    if ( ( index = PHOENIX::CLIO::findInArgv( { "historyTime", "hT" }, argc, argv, 0, "--" ) ) != -1 ) {
        output_history_start_time = PHOENIX::CLIO::getNextInput( argv, argc, "history_time", ++index );
        output_history_matrix_every = int( PHOENIX::CLIO::getNextInput( argv, argc, "history_time_every", index ) );
    }

    p.periodic_boundary_x = false;
    p.periodic_boundary_y = false;
    if ( ( index = PHOENIX::CLIO::findInArgv( "--boundary", argc, argv ) ) != -1 ) {
        auto boundary_x = PHOENIX::CLIO::getNextStringInput( argv, argc, "boundary_x", ++index );
        auto boundary_y = PHOENIX::CLIO::getNextStringInput( argv, argc, "boundary_y", index );
        if ( boundary_x == "periodic" ) {
            p.periodic_boundary_x = true;
        }
        if ( boundary_y == "periodic" ) {
            p.periodic_boundary_y = true;
        }
    }

    // Initialize t_0 as 0.
    p.t = 0.0;
    if ( ( index = PHOENIX::CLIO::findInArgv( "--t0", argc, argv ) ) != -1 ) {
        p.t = PHOENIX::CLIO::getNextInput( argv, argc, "t0", ++index );
        std::cout << PHOENIX::CLIO::prettyPrint( "Overwritten (initial) t to " + PHOENIX::CLIO::to_str( p.t ), PHOENIX::CLIO::Control::Warning ) << std::endl;
    }

    // Even though one probably shouldn't do this, here we read the electron charge, hbar and electron mass from the commandline
    if ( ( index = PHOENIX::CLIO::findInArgv( "--hbar", argc, argv ) ) != -1 ) {
        p.h_bar = PHOENIX::CLIO::getNextInput( argv, argc, "hbar", ++index );
    }
    if ( ( index = PHOENIX::CLIO::findInArgv( { "electron_charge", "e" }, argc, argv, 0, "--" ) ) != -1 ) {
        p.e_e = PHOENIX::CLIO::getNextInput( argv, argc, "e", ++index );
    }
    if ( ( index = PHOENIX::CLIO::findInArgv( { "me", "m_e", "electron_mass" }, argc, argv, 0, "--" ) ) != -1 ) {
        p.m_e = PHOENIX::CLIO::getNextInput( argv, argc, "me", ++index );
    }
    // We can also directly set h_bar_scaled, which will result in hbar, e and me to be ignored
    if ( ( index = PHOENIX::CLIO::findInArgv( { "hbarscaled", "hbar_scaled", "hbars" }, argc, argv, 0, "--" ) ) != -1 ) {
        p.h_bar_s = PHOENIX::CLIO::getNextInput( argv, argc, "hbars", ++index );
    }

    //////////////////////////////
    // Custom Read-Ins go here! //
    //////////////////////////////

    // Pumps
    pump = PHOENIX::Envelope::fromCommandlineArguments( argc, argv, "pump", true /* Can have oscillation component */ );
    // Potential
    potential = PHOENIX::Envelope::fromCommandlineArguments( argc, argv, "potential", true /* Can have oscillation component */ );
    // Pulses
    pulse = PHOENIX::Envelope::fromCommandlineArguments( argc, argv, "pulse", true /* Can have oscillation component */ );
    // FFT Mask
    fft_mask = PHOENIX::Envelope::fromCommandlineArguments( argc, argv, "fftMask", false );
    // Initial State and Reservoir
    initial_state = PHOENIX::Envelope::fromCommandlineArguments( argc, argv, { "initState", "initialState", "iS" }, false );
    initial_reservoir = PHOENIX::Envelope::fromCommandlineArguments( argc, argv, { "initReservoir", "initialReservoir", "iR" }, false );

    // Set evaluation flags
    use_reservoir = true;
    use_pumps = pump.size() > 0;
    use_pulses = pulse.size() > 0;
    use_potentials = potential.size() > 0;
    use_fft_mask = fft_mask.size() > 0;
    use_stochastic = p.stochastic_amplitude > 0.0;
    if ( pump.size() == 0 && initial_reservoir.size() == 0 ) {
        use_reservoir = false;
    }
    if ( ( index = PHOENIX::CLIO::findInArgv( "-noReservoir", argc, argv ) ) != -1 ) {
        use_reservoir = false;
    }

    // --benchmark [from <ps>] [to <ps>] [filter <glob>] [path <dir>] [warmup <n>] [iter <n>] [verbose]
    //   the RUNTIME benchmark: in-situ sampling of a live simulation.
    //
    // --benchmark kernels [reps <n>] [batch <n>] [warmup <n>] [maxorder <n>] [flushmb <n>] [nocold] [filter <glob>] [path <dir>]
    //   the ISOLATED kernel benchmark: a separate run mode (source/bench_kernels.cu).
    //
    // `kernels` must be the FIRST token of the block, and it selects a different
    // keyword vocabulary rather than adding to this one. The two modes measure
    // different things and their knobs mean different things — `warmup` is
    // "samples to discard" for the runtime benchmark and "untimed replays" for
    // the isolated one — so sharing one vocabulary would make `--benchmark
    // warmup 5` silently mean whichever the reader did not have in mind.
    {
        int flag_idx = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-benchmark", "--benchmark" }, argc, argv );
        if ( flag_idx != -1 && flag_idx + 1 < argc && std::string( argv[flag_idx + 1] ) == "kernels" ) {
            auto& kb = benchmark.kernels;
            kb.enabled = true;
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
            bool nocold = false;
            for ( int i = flag_idx + 2; i < block_end; ) { // +2: skip "kernels" itself
                const int before = i;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "reps", kb.reps, "benchmark kernels" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "batch", kb.batch, "benchmark kernels" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "warmup", kb.warmup, "benchmark kernels" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "maxorder", kb.maxorder, "benchmark kernels" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "flushmb", kb.flushmb, "benchmark kernels" ) ) continue;
                // Reused verbatim from the runtime benchmark: same meaning, same
                // glob syntax, so they should not be spelled differently.
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "filter", benchmark.filter, "benchmark kernels" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "path", benchmark.path, "benchmark kernels" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "nocold", nocold ) ) continue;
                if ( i == before ) {
                    std::cout << PHOENIX::CLIO::prettyPrint( "Unknown --benchmark kernels keyword '" + std::string( argv[i] ) + "' ignored", PHOENIX::CLIO::Control::Warning ) << std::endl;
                    i++;
                }
            }
            if ( nocold ) kb.cold = false;
            // NOT benchmark.enabled: the isolated mode must never switch on the
            // in-situ timestamping it exists to replace. Turning both on would
            // put event nodes back into the very plans it batches.
            benchmark.enabled = false;
            std::cout << PHOENIX::CLIO::prettyPrint( "Isolated kernel benchmark: warmup=" + std::to_string( kb.warmup ) +
                                                     "  batch=" + std::to_string( kb.batch ) + "  reps=" + std::to_string( kb.reps ) +
                                                     "  maxorder=" + ( kb.maxorder > 0 ? std::to_string( kb.maxorder ) : std::string( "<iterator k_max>" ) ) +
                                                     ( kb.cold ? "  hot+cold" : "  hot only" ) +
                                                     ( kb.flushmb > 0 ? "  flush=" + std::to_string( kb.flushmb ) + "MB" : "" ) +
                                                     ( benchmark.filter.empty() ? "" : "  filter='" + benchmark.filter + "'" ) +
                                                     ( benchmark.path.empty() ? "" : "  path='" + benchmark.path + "'" ),
                                                     PHOENIX::CLIO::Control::Info ) << std::endl;
        } else if ( flag_idx != -1 ) {
            benchmark.enabled = true;
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
            bool verbose = false;
            std::string max_space_text;
            for ( int i = flag_idx + 1; i < block_end; ) {
                const int before = i;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "from", benchmark.from, "benchmark" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "to", benchmark.to, "benchmark" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "filter", benchmark.filter, "benchmark" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "path", benchmark.path, "benchmark" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "peak", benchmark.peak_gbs, "benchmark" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "every", benchmark.every, "benchmark" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "warmup", benchmark.warmup, "benchmark" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "iter", benchmark.iter, "benchmark" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "max-space", max_space_text, "benchmark" ) ) {
                    benchmark.max_space = parseSizeBytes( max_space_text );
                    if ( benchmark.max_space == 0 )
                        std::cout << PHOENIX::CLIO::prettyPrint( "Invalid --benchmark max-space value '" + max_space_text + "' — using default 1 GB", PHOENIX::CLIO::Control::Warning ) << std::endl;
                    continue;
                }
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "verbose", verbose ) ) continue;
                if ( i == before ) {
                    std::cout << PHOENIX::CLIO::prettyPrint( "Unknown --benchmark keyword '" + std::string( argv[i] ) + "' ignored", PHOENIX::CLIO::Control::Warning ) << std::endl;
                    i++;
                }
            }
            benchmark.verbose = verbose ? 1 : 0;
            std::cout << PHOENIX::CLIO::prettyPrint( "Benchmarking enabled" + ( benchmark.filter.empty() ? "" : "  filter='" + benchmark.filter + "'" ) +
                                                     "  window=[" + PHOENIX::CLIO::to_str( benchmark.from ) + ".." +
                                                     ( benchmark.to > 0.0 ? PHOENIX::CLIO::to_str( benchmark.to ) : std::string( "t_end" ) ) + "] ps" +
                                                     ( benchmark.path.empty() ? "" : "  path='" + benchmark.path + "'" ) +
                                                     ( benchmark.warmup > 0 ? "  warmup=" + std::to_string( benchmark.warmup ) : "" ) +
                                                     ( benchmark.iter > 0 ? "  iter=" + std::to_string( benchmark.iter ) : "" ) +
                                                     "  max-space=" + std::to_string( benchmark.maxSpaceBytes() / ( 1024ull * 1024 ) ) + "MB" +
                                                     ( benchmark.verbose ? "  verbose" : "" ),
                                                     PHOENIX::CLIO::Control::Info ) << std::endl;
        }
    }

    // --debug [kernels [<glob>]] [path <dir>] [stdout] [cuda]
    // Developer inspection of the JIT pipeline. Keyword grammar matches the
    // --benchmark block: keywords run until the next dash-prefixed flag. The
    // token directly after `kernels`, if it is not itself a keyword, is the
    // name filter, so `--debug kernels sum*` reads the way it looks.
    {
        int flag_idx = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-debug", "--debug" }, argc, argv );
        if ( flag_idx != -1 ) {
            // The config-file line separator counts as a keyword here so that a
            // trailing "--debug kernels" line does not swallow it as the filter.
            const auto is_keyword = []( const std::string& t ) {
                return t == "kernels" || t == "path" || t == "stdout" || t == "cuda" || isBlockSeparator( t.c_str() );
            };
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
            bool saw_topic = false;
            for ( int i = flag_idx + 1; i < block_end; ) {
                const int before = i;
                if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "kernels", debug.dump_kernels ) ) {
                    saw_topic = true;
                    // The token right after the topic is its filter, unless it is
                    // another keyword. Not a keyword+value pair, so matchKeyword
                    // cannot express it.
                    if ( i < block_end && !is_keyword( argv[i] ) ) debug.filter = argv[i++];
                    continue;
                }
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "path", debug.path, "debug" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "stdout", debug.to_stdout ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "cuda", debug.dump_cuda ) ) continue;
                if ( i == before ) {
                    std::cout << PHOENIX::CLIO::prettyPrint( "Unknown --debug keyword '" + std::string( argv[i] ) + "' ignored", PHOENIX::CLIO::Control::Warning ) << std::endl;
                    i++;
                }
            }
            // Bare `--debug` is almost certainly a typo for a topic, not a request
            // to do nothing quietly.
            if ( !saw_topic ) {
                debug.dump_kernels = true;
                std::cout << PHOENIX::CLIO::prettyPrint( "--debug given without a topic — assuming 'kernels'", PHOENIX::CLIO::Control::Warning ) << std::endl;
            }
            if ( debug.dump_kernels )
                std::cout << PHOENIX::CLIO::prettyPrint( "Kernel dumping enabled" + ( debug.filter.empty() ? "" : "  filter='" + debug.filter + "'" ) +
                                                         ( debug.path.empty() ? "" : "  path='" + debug.path + "'" ) +
                                                         ( debug.dump_cuda ? "  +cuda" : "" ) + ( debug.to_stdout ? "  +stdout" : "" ),
                                                         PHOENIX::CLIO::Control::Info ) << std::endl;
        }
    }

    // --jit [nostall | stall | stallfor <ps>] [alwaysrecompile] [cache <dir> | nocache]
    //       [noprewarm] [workers <n>] [verbose]
    // JIT compile policy. Keyword grammar matches the --benchmark block; keywords
    // stop at the next dash-prefixed flag.
    {
        int flag_idx = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-jit", "--jit" }, argc, argv );
        if ( flag_idx != -1 ) {
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
            // Shared sink for the valueless keywords whose effect is applied in
            // the branch itself (matchKeyword needs a bool& it can set).
            bool kw = false;
            bool saw_keyword = false;
            for ( int i = flag_idx + 1; i < block_end; ) {
                const int before = i;
                if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
                // The three stall keywords are mutually exclusive; the last one
                // given wins, so they are matched independently and folded below.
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
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "stallfor", jit.stall_for, "jit" ) ) {
                    // `stallfor 0` is a stall with extra steps — treat it as one.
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
                if ( i == before ) {
                    std::cout << PHOENIX::CLIO::prettyPrint( "Unknown --jit keyword '" + std::string( argv[i] ) + "' ignored", PHOENIX::CLIO::Control::Warning ) << std::endl;
                    i++;
                }
            }
            // Bare `--jit` selects nothing; say so rather than silently doing nothing.
            if ( !saw_keyword )
                std::cout << PHOENIX::CLIO::prettyPrint( "--jit given without a keyword — using the defaults", PHOENIX::CLIO::Control::Warning ) << std::endl;
            if ( jit.workers < 1 ) {
                std::cout << PHOENIX::CLIO::prettyPrint( "--jit workers must be at least 1 — using 1", PHOENIX::CLIO::Control::Warning ) << std::endl;
                jit.workers = 1;
            }
            if ( jit.no_cache && !jit.cache_dir.empty() )
                std::cout << PHOENIX::CLIO::prettyPrint( "--jit nocache overrides cache '" + jit.cache_dir + "'", PHOENIX::CLIO::Control::Warning ) << std::endl;
            std::cout << PHOENIX::CLIO::prettyPrint(
                             std::string( "JIT policy: " ) +
                                 ( jit.stall == JitConfig::Stall::Always ? "stall"
                                   : jit.stall == JitConfig::Stall::After
                                       ? "stallfor " + PHOENIX::CLIO::to_str( jit.stall_for ) + " ps"
                                       : "nostall" ) +
                                 ( jit.no_cache ? "  nocache"
                                                : ( jit.cache_dir.empty() ? "" : "  cache='" + jit.cache_dir + "'" ) ) +
                                 ( jit.always_recompile ? "  alwaysrecompile" : "" ) +
                                 ( jit.prewarm ? "" : "  noprewarm" ) +
                                 ( jit.workers > 1 ? "  workers=" + std::to_string( jit.workers ) : "" ) +
                                 ( jit.verbose ? "  verbose" : "" ),
                             PHOENIX::CLIO::Control::Info )
                      << std::endl;
        }
    }

    // --autotune [off | on] [blocks <b> <b> ...] [warmup <n>] [reps <n>]
    // Launch-shape autotuning: tuning is off unless this
    // flag is given; the mere presence of --autotune enables it, and `off`
    // disables it again. The first run per {device, driver, precision, grid,
    // feature flags} sweeps block sizes + subgrid layouts and caches the winner
    // in the JIT disk cache. Keyword grammar matches the --jit block; keywords
    // stop at the next dash-prefixed flag. `blocks` consumes every following
    // token until the next flag/keyword.
    {
        int flag_idx = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-autotune", "--autotune" }, argc, argv );
        if ( flag_idx != -1 ) {
            autotune.enabled = true; // flag present -> tuning on (default is off)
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
                // `force` implies `on`: asking for a fresh sweep and leaving
                // tuning disabled cannot be what anyone meant.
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
                    for ( ++i; i < block_end && argv[i][0] != '-'; ++i ) {
                        // End of the config line ends the list.
                        if ( isBlockSeparator( argv[i] ) ) break;
                        try {
                            const int b = std::stoi( argv[i] );
                            if ( b > 0 ) autotune.block_sizes.push_back( (Type::uint32)b );
                        } catch ( const std::exception& ) {
                            std::cout << PHOENIX::CLIO::prettyPrint( "Invalid --autotune block size '" + std::string( argv[i] ) + "' ignored", PHOENIX::CLIO::Control::Warning ) << std::endl;
                        }
                    }
                    continue;
                }
                if ( i == before ) {
                    std::cout << PHOENIX::CLIO::prettyPrint( "Unknown --autotune keyword '" + std::string( argv[i] ) + "' ignored", PHOENIX::CLIO::Control::Warning ) << std::endl;
                    i++;
                }
            }
            if ( autotune.block_sizes.empty() )
                autotune.block_sizes = { 128, 256, 512, 1024 };
            if ( autotune.warmup < 0 ) {
                std::cout << PHOENIX::CLIO::prettyPrint( "--autotune warmup must be >= 0 — using 10", PHOENIX::CLIO::Control::Warning ) << std::endl;
                autotune.warmup = 10;
            }
            if ( autotune.reps < 1 ) {
                std::cout << PHOENIX::CLIO::prettyPrint( "--autotune reps must be >= 1 — using 30", PHOENIX::CLIO::Control::Warning ) << std::endl;
                autotune.reps = 30;
            }
            std::cout << PHOENIX::CLIO::prettyPrint(
                             std::string( "Autotuning: " ) + ( autotune.enabled ? "enabled" : "disabled" ) +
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
                                 "  report=" + ( autotune.path.empty() ? "<--path>/autotune.txt (default)" : "'" + autotune.path + "'" ),
                             PHOENIX::CLIO::Control::Info )
                      << std::endl;
        }
    }

    // --harness <spec-file> [warmup <n>] [reps <n>] [path <dir>] [detail]
    // Informal config-matrix benchmark. Keyword grammar matches the --benchmark
    // block; keywords stop at the next dash-prefixed flag.
    {
        int flag_idx = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-harness", "--harness" }, argc, argv );
        if ( flag_idx != -1 ) {
            const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
            int i = flag_idx + 1;
            // The spec file is positional: it is the first token of the block.
            if ( i < block_end ) harness.spec = argv[i++];
            for ( ; i < block_end; ) {
                const int before = i;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "warmup", harness.warmup, "harness" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "reps", harness.reps, "harness" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "path", harness.path, "harness" ) ) continue;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "detail", harness.detail ) ) continue;
                if ( i == before ) {
                    std::cout << PHOENIX::CLIO::prettyPrint( "Unknown --harness keyword '" + std::string( argv[i] ) + "' ignored", PHOENIX::CLIO::Control::Warning ) << std::endl;
                    i++;
                }
            }
            if ( harness.spec.empty() )
                std::cout << PHOENIX::CLIO::prettyPrint( "--harness needs a spec file as its first argument", PHOENIX::CLIO::Control::Warning ) << std::endl;
            else
                std::cout << PHOENIX::CLIO::prettyPrint( "Benchmark harness: spec='" + harness.spec + "'  warmup=" + std::to_string( harness.warmup ) +
                                                         "  reps=" + std::to_string( harness.reps ) + "  path=" + ( harness.path.empty() ? "<--path>/benchmarks/ (default)" : "'" + harness.path + "'" ) +
                                                         ( harness.detail ? "  detail" : "" ),
                                                         PHOENIX::CLIO::Control::Info ) << std::endl;
        }
    }

    if ( ( index = PHOENIX::CLIO::findInArgv( "--timeline", argc, argv ) ) != -1 )
        timeline_filepath = PHOENIX::CLIO::getNextStringInput( argv, argc, "timeline", ++index );

    if ( ( index = PHOENIX::CLIO::findInArgv( "--timeline-offset", argc, argv ) ) != -1 )
        timeline.time_offset = PHOENIX::CLIO::getNextInput( argv, argc, "timeline-offset", ++index );

    if ( PHOENIX::CLIO::findInArgv( "-dense", argc, argv ) != -1 ) {
        use_dense      = true;
        use_reservoir  = true;
        use_pumps      = true;
        use_pulses     = true;
        use_potentials = true;
        use_fft_mask   = true;
        // use_stochastic intentionally NOT forced: requires nonzero amplitude to be physically valid
        std::cout << PHOENIX::CLIO::prettyPrint( "Dense mode: all matrices allocated at startup", PHOENIX::CLIO::Control::Info ) << std::endl;
    }

    std::cout << PHOENIX::CLIO::prettyPrint( "Using Reservoir: " + std::to_string( use_reservoir ), PHOENIX::CLIO::Control::Info ) << std::endl;
    std::cout << PHOENIX::CLIO::prettyPrint( "Using Pumps: " + std::to_string( use_pumps ), PHOENIX::CLIO::Control::Info ) << std::endl;
    std::cout << PHOENIX::CLIO::prettyPrint( "Using Pulses: " + std::to_string( use_pulses ), PHOENIX::CLIO::Control::Info ) << std::endl;
    std::cout << PHOENIX::CLIO::prettyPrint( "Using Potentials: " + std::to_string( use_potentials ), PHOENIX::CLIO::Control::Info ) << std::endl;
    std::cout << PHOENIX::CLIO::prettyPrint( "Using Stochastic: " + std::to_string( use_stochastic ), PHOENIX::CLIO::Control::Info ) << std::endl;

    // Startup backend capability report: active backend, precision support,
    // compute devices, and available RNG engines.
    printCapabilities();

    ///////////////////////////////////////
    // Custom Envelope Read-Ins go here! //
    ///////////////////////////////////////
}

void PHOENIX::SystemParameters::buildDtScheduleFromEnvelopes() {
    // Translate per-envelope ads settings into dt_schedule entries.
    // Must be called AFTER calculateAuto() so base_dt is finalised.
    auto process = [&]( const PHOENIX::Envelope& env ) {
        using AdsMode = PHOENIX::Envelope::AdsMode;
        using Temporal = PHOENIX::Envelope::Temporal;
        for ( int i = 0; i < env.size(); i++ ) {
            if ( env.ads_mode[i] == AdsMode::None ) continue;
            int g = env.group_identifier[i];
            PHOENIX::Type::real ads_dt;
            if ( env.ads_mode[i] == AdsMode::Auto ) {
                if ( ( env.temporal[g] & Temporal::Constant ) || env.sigma[g] <= 0 ) {
                    std::cout << PHOENIX::CLIO::prettyPrint( "ads=auto: skipping component with Constant or zero-sigma temporal", PHOENIX::CLIO::Control::Warning ) << std::endl;
                    continue;
                }
                ads_dt = env.sigma[g] / 10.0;
            } else {
                ads_dt = env.ads_value[i];
            }
            if ( env.temporal[g] & Temporal::Constant ) {
                dt_schedule.emplace_back( 0.0, ads_dt );
            } else {
                PHOENIX::Type::real t_start = std::max<PHOENIX::Type::real>( 0.0, env.t0[g] - 5.0 * env.sigma[g] );
                PHOENIX::Type::real t_end   = env.t0[g] + 5.0 * env.sigma[g];
                dt_schedule.emplace_back( t_start, ads_dt );
                dt_schedule.emplace_back( t_end, base_dt );
            }
        }
    };
    process( pump );
    process( pulse );
    process( potential );
    // Re-sort after merging envelope-derived entries with explicit --dt-adaptive entries
    if ( !dt_schedule.empty() ) {
        std::sort( dt_schedule.begin(), dt_schedule.end(), []( const auto& a, const auto& b ) { return a.first < b.first; } );
        std::cout << PHOENIX::CLIO::prettyPrint( "Final dt schedule has " + std::to_string( dt_schedule.size() ) + " entries", PHOENIX::CLIO::Control::Info ) << std::endl;
    }
}

std::string PHOENIX::SystemParameters::toRunstring() const {
    std::ostringstream ss;
    constexpr int prec = std::numeric_limits<Type::real>::max_digits10;
    ss << std::setprecision( prec );

    // Grid
    ss << "--N " << p.N_c << " " << p.N_r << "\n";
    ss << "--L " << p.L_x << " " << p.L_y << "\n";
    if ( p.subgrids_columns > 0 )
        ss << "--subgrids " << p.subgrids_columns << " " << p.subgrids_rows << "\n";

    // Time
    ss << "--tmax " << t_max << "\n";
    if ( !do_overwrite_dt )
        ss << "--tstep " << p.dt << "\n";
    ss << "--outEvery " << output_every << "\n";
    if ( use_fft_mask )
        ss << "--fftEvery " << fft_every << "\n";
    if ( use_adaptive_timestep ) {
        ss << "-adaptive\n";
        ss << "--rkvdt " << dt_min << " " << dt_max << "\n";
        ss << "--tol " << tolerance << "\n";
    }
    if ( !dt_schedule.empty() ) {
        ss << "--dt-adaptive";
        for ( const auto& [t, dt] : dt_schedule )
            ss << " " << t << " " << dt;
        ss << "\n";
    }
    if ( iterator != "RK4" )
        ss << "--iterator " << iterator << "\n";
    if ( backend != BackendRegistry::defaultBackend().name )
        ss << "--backend " << backend << "\n";

    // Physics
    ss << "--gammaC " << p.gamma_c << "\n";
    ss << "--gammaR " << p.gamma_r << "\n";
    ss << "--gc " << p.g_c << "\n";
    ss << "--gr " << p.g_r << "\n";
    ss << "--R " << p.R << "\n";
    ss << "--g_pm " << p.g_pm << "\n";
    ss << "--deltaLT " << p.delta_LT << "\n";

    // Twin mode
    if ( use_twin_mode )
        ss << "-tetm\n";

    // Physical constants
    ss << "--meff " << p.m_eff << "\n";
    ss << "--hbarscaled " << p.h_bar_s << "\n";

    // Stochastic
    if ( p.stochastic_amplitude > 0 ) {
        ss << "--dw " << p.stochastic_amplitude;
        if ( noise_type != "gauss" ) ss << " " << noise_type;
        if ( noise_type == "perlin" ) ss << " " << noise_correlation_length;
        ss << "\n";
    }
    if ( imag_time_amplitude != 0 )
        ss << "--imagTime " << imag_time_amplitude << "\n";

    // History matrix window / interval (the region itself is emitted via --historyMatrix above)
    if ( output_history_end_time > 0.0 )
        ss << "--historyEndTime " << output_history_end_time << "\n";
    if ( history_interval_ps > 0.0 )
        ss << "--historyInterval " << history_interval_ps << "\n";

    // Boundary conditions
    ss << "--boundary "
       << ( p.periodic_boundary_x ? "periodic" : "zero" ) << " "
       << ( p.periodic_boundary_y ? "periodic" : "zero" ) << "\n";

    // Random initialization
    if ( randomly_initialize_system )
        ss << "--initRandom " << random_system_amplitude << " " << random_seed << "\n";

    // Reservoir suppression
    if ( !use_reservoir && pump.size() > 0 )
        ss << "-noReservoir\n";

    // Envelopes
    if ( pump.size() > 0 )            ss << pump.toRunstring( "pump" );
    if ( potential.size() > 0 )       ss << potential.toRunstring( "potential" );
    if ( pulse.size() > 0 )           ss << pulse.toRunstring( "pulse" );
    if ( mask.size() > 0 )            ss << mask.toRunstring( "mask" );
    if ( fft_mask.size() > 0 )        ss << fft_mask.toRunstring( "fftMask" );
    if ( initial_state.size() > 0 )   ss << initial_state.toRunstring( "initialState" );
    if ( initial_reservoir.size() > 0 ) ss << initial_reservoir.toRunstring( "initialReservoir" );

    // JIT / autotune / debug keyword blocks. Each is emitted only where the live
    // config differs from the struct defaults, so an ordinary run stays terse,
    // and each is the exact inverse of its parser above: keyword order matters
    // wherever a keyword consumes trailing tokens (`blocks`, `kernels`).
    {
        const JitConfig def{};
        std::ostringstream kw;
        kw << std::setprecision( prec );
        if ( jit.stall == JitConfig::Stall::Always ) {
            kw << " stall";
        } else if ( jit.stall == JitConfig::Stall::After ) {
            // The parser folds `stallfor <=0` into Stall::Always, so a
            // non-positive window is emitted as the plain stall it means.
            if ( jit.stall_for > Type::real( 0 ) )
                kw << " stallfor " << jit.stall_for;
            else
                kw << " stall";
        }
        if ( jit.always_recompile ) kw << " alwaysrecompile";
        // Both are emitted when both are set: that is the state the parser
        // produces for `cache <dir> nocache` (it warns, but keeps both).
        if ( !jit.cache_dir.empty() ) kw << " cache " << jit.cache_dir;
        if ( jit.no_cache ) kw << " nocache";
        if ( !jit.prewarm ) kw << " noprewarm";
        if ( jit.workers != def.workers ) kw << " workers " << jit.workers;
        if ( jit.verbose ) kw << " verbose";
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
            // `force` implies `on` in the parser, so it must come before `off`
            // for a forced-but-disabled config to survive the round trip.
            if ( autotune.force ) kw << " force";
            // The flag's mere presence enables tuning; `off` undoes that.
            if ( !autotune.enabled ) kw << " off";
            if ( autotune.warmup != def.warmup ) kw << " warmup " << autotune.warmup;
            if ( autotune.reps != def.reps ) kw << " reps " << autotune.reps;
            if ( !autotune.path.empty() ) kw << " path " << autotune.path;
            // `blocks` swallows every following non-flag token, so it goes last.
            if ( autotune.block_sizes != def.block_sizes ) {
                kw << " blocks";
                for ( const auto b : autotune.block_sizes )
                    kw << " " << b;
            }
            ss << "--autotune" << kw.str() << "\n";
        }
    }

    // Only `kernels` is emitted as a topic: a --debug block without it makes the
    // parser assume `kernels` anyway, and DebugConfig::any() gates on it, so a
    // cuda/stdout-only config is inert and has no faithful CLI spelling.
    if ( debug.dump_kernels ) {
        ss << "--debug kernels";
        if ( !debug.filter.empty() ) ss << " " << debug.filter;
        if ( debug.to_stdout ) ss << " stdout";
        if ( debug.dump_cuda ) ss << " cuda";
        if ( !debug.path.empty() ) ss << " path " << debug.path;
        ss << "\n";
    }

    if ( !timeline_filepath.empty() )
        ss << "--timeline " << timeline_filepath << "\n";

    if ( timeline.time_offset != Type::real( 0 ) )
        ss << "--timeline-offset " << timeline.time_offset << "\n";

    return ss.str();
}