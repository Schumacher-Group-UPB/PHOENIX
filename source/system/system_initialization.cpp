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
#include "solver/iterator_config.hpp" // TODO: weg
#include "backend/backend.hpp"
#include "omp.h"

namespace {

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

    // Capability-based precision refusal (D-5/D-39): a backend without fp64
    // support cannot run an fp64 binary. CUDA supports both, so this only fires
    // once a non-fp64 backend (e.g. Vulkan/MoltenVK) is compiled in.
#ifndef USE_32_BIT_PRECISION
    if ( const auto* backend_info = BackendRegistry::find( backend );
         backend_info && !backend_info->supports_fp64 ) {
        std::cout << PHOENIX::CLIO::prettyPrint( "Backend '" + backend + "' does not support double precision (fp64).", PHOENIX::CLIO::Control::FullError ) << std::endl;
        std::cout << PHOENIX::CLIO::prettyPrint( "Rebuild with -DPRECISION=fp32 (single precision) to use this backend.", PHOENIX::CLIO::Control::FullError ) << std::endl;
        exit( 1 );
    }
#endif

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


    // TODO: das hier muss durch die static factory map iterieren
    /**
    if ( Iterator::available.find( iterator ) == Iterator::available.end() || !Iterator::available.at(iterator).implemented ) {
        std::cout << PHOENIX::CLIO::prettyPrint( "Iterator '" + iterator + "' is not implemented. Falling back to 'RK4'", PHOENIX::CLIO::Control::Warning ) << std::endl;
        std::cout << PHOENIX::CLIO::prettyPrint( "Available iterators are: ", PHOENIX::CLIO::Control::Info ) << std::endl;
        for ( auto& it : Iterator::available ) {
            std::cout << PHOENIX::CLIO::prettyPrint( " - " + it.first + ": " + std::string(it.second.name) + (it.second.implemented ? "" : "(not implemented)"), PHOENIX::CLIO::Control::Info ) << std::endl;
        }
        iterator = "RK4";
    }
    // TODO: im rahmen des iterator reworks muss das hier weg! das wird erst im solver gemacht
    p.halo_size = Iterator::available.at(iterator).halo_size;
    std::cout << PHOENIX::CLIO::prettyPrint( "Using iterator '" + iterator + " - " + std::string(Iterator::available.at(iterator).name) + "' with halo size " + std::to_string( p.halo_size ), PHOENIX::CLIO::Control::Info ) << std::endl; 
    std::cout << PHOENIX::CLIO::prettyPrint( "Butcher Tableau: ", PHOENIX::CLIO::Control::Info ) << std::endl;
    std::cout << Iterator::available.at( iterator ).butcher_tableau << std::endl;
     */
    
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
    {
        int flag_idx = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-benchmark", "--benchmark" }, argc, argv );
        if ( flag_idx != -1 ) {
            benchmark.enabled = true;
            int i = flag_idx + 1;
            while ( i < argc ) {
                std::string tok = argv[i];
                if ( !tok.empty() && tok[0] == '-' && tok != "-" ) break; // next flag
                // Keyword+value: read the value through a local index (getNextInput
                // advances it past the value), then continue from there so the next
                // keyword is NOT skipped.
                if ( tok == "from" && i + 1 < argc ) {
                    int v = i + 1;
                    benchmark.from = PHOENIX::CLIO::getNextInput( argv, argc, "benchmark.from", v );
                    i = v;
                    continue;
                } else if ( tok == "to" && i + 1 < argc ) {
                    int v = i + 1;
                    benchmark.to = PHOENIX::CLIO::getNextInput( argv, argc, "benchmark.to", v );
                    i = v;
                    continue;
                } else if ( tok == "filter" && i + 1 < argc ) {
                    int v = i + 1;
                    benchmark.filter = PHOENIX::CLIO::getNextStringInput( argv, argc, "benchmark.filter", v );
                    i = v;
                    continue;
                } else if ( tok == "path" && i + 1 < argc ) {
                    int v = i + 1;
                    benchmark.path = PHOENIX::CLIO::getNextStringInput( argv, argc, "benchmark.path", v );
                    i = v;
                    continue;
                } else if ( tok == "warmup" && i + 1 < argc ) {
                    int v = i + 1;
                    benchmark.warmup = (int)PHOENIX::CLIO::getNextInput( argv, argc, "benchmark.warmup", v );
                    i = v;
                    continue;
                } else if ( tok == "iter" && i + 1 < argc ) {
                    int v = i + 1;
                    benchmark.iter = (int)PHOENIX::CLIO::getNextInput( argv, argc, "benchmark.iter", v );
                    i = v;
                    continue;
                } else if ( tok == "max-space" && i + 1 < argc ) {
                    benchmark.max_space = parseSizeBytes( argv[i + 1] );
                    if ( benchmark.max_space == 0 ) {
                        std::cout << PHOENIX::CLIO::prettyPrint( "Invalid --benchmark max-space value '" + std::string( argv[i + 1] ) + "' — using default 1 GB", PHOENIX::CLIO::Control::Warning ) << std::endl;
                        benchmark.max_space = 0; // 0 == default
                    }
                    i += 2;
                    continue;
                } else if ( tok == "verbose" ) {
                    benchmark.verbose = 1;
                    i++;
                    continue;
                }
                std::cout << PHOENIX::CLIO::prettyPrint( "Unknown --benchmark keyword '" + tok + "' ignored", PHOENIX::CLIO::Control::Warning ) << std::endl;
                i++;
            }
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

    // --harness <spec-file> [warmup <n>] [reps <n>] [out <dir>] [detail]
    // Informal config-matrix benchmark (subplan 10). Keyword grammar matches the
    // --benchmark block; keywords stop at the next dash-prefixed flag.
    {
        int flag_idx = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-harness", "--harness" }, argc, argv );
        if ( flag_idx != -1 ) {
            int i = flag_idx + 1;
            bool have_spec = false;
            while ( i < argc ) {
                std::string tok = argv[i];
                if ( !tok.empty() && tok[0] == '-' && tok != "-" ) break; // next flag
                if ( !have_spec ) {
                    harness.spec = tok;
                    have_spec = true;
                    i++;
                    continue;
                }
                // Keyword+value: read through a local index (getNextInput advances
                // it past the value), then continue from there — the trailing loop
                // increment is bypassed so the next keyword is not skipped.
                if ( tok == "warmup" && i + 1 < argc ) {
                    int v = i + 1;
                    harness.warmup = (int)PHOENIX::CLIO::getNextInput( argv, argc, "harness.warmup", v );
                    i = v;
                    continue;
                } else if ( tok == "reps" && i + 1 < argc ) {
                    int v = i + 1;
                    harness.reps = (int)PHOENIX::CLIO::getNextInput( argv, argc, "harness.reps", v );
                    i = v;
                    continue;
                } else if ( tok == "out" && i + 1 < argc ) {
                    int v = i + 1;
                    harness.out = PHOENIX::CLIO::getNextStringInput( argv, argc, "harness.out", v );
                    i = v;
                    continue;
                } else if ( tok == "detail" ) {
                    harness.detail = true;
                    i++;
                    continue;
                }
                std::cout << PHOENIX::CLIO::prettyPrint( "Unknown --harness keyword '" + tok + "' ignored", PHOENIX::CLIO::Control::Warning ) << std::endl;
                i++;
            }
            if ( !have_spec )
                std::cout << PHOENIX::CLIO::prettyPrint( "Unknown --harness spec file (first token) ignored", PHOENIX::CLIO::Control::Warning ) << std::endl;
            else
                std::cout << PHOENIX::CLIO::prettyPrint( "Benchmark harness: spec='" + harness.spec + "'  warmup=" + std::to_string( harness.warmup ) +
                                                         "  reps=" + std::to_string( harness.reps ) + "  out=" + ( harness.out.empty() ? "<--path>/benchmarks/ (default)" : "'" + harness.out + "'" ) +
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

    // Startup backend capability report (D-34): active backend, precision
    // support, compute devices, and available RNG engines.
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

    if ( !timeline_filepath.empty() )
        ss << "--timeline " << timeline_filepath << "\n";

    if ( timeline.time_offset != Type::real( 0 ) )
        ss << "--timeline-offset " << timeline.time_offset << "\n";

    return ss.str();
}