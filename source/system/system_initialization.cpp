/**
 * @file system_initialization.cpp
 * @brief SystemParameters::init, the ordered driver of the command-line clause parsers in source/system/cli/.
 */

#include <stdexcept>
#include <string>
#include "system/system_parameters.hpp"
#include "system/parameter_registry.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "backend/backend.hpp"
#ifdef PHOENIX_BACKEND_CUDA
    #include "backend/cuda/cuda_availability.hpp"
#endif
#ifdef PHOENIX_BACKEND_VULKAN
    #include "backend/vulkan/vk_capabilities.hpp"
#endif
#include "omp.h"
#include "system/cli_clause_helpers.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Refuses a double-precision run the selected backend or device cannot execute.
 * @param[in] sys [const SystemParameters&] Parameters carrying the precision ceiling, backend and device.
 * @throws std::runtime_error when the backend or the Vulkan device lacks fp64 support.
 */
void checkFp64Supported( const SystemParameters& sys ) {
    if ( sys.precision != DSL::PrecisionCeiling::FP64 ) return;
    if ( const auto* backend_info = BackendRegistry::find( sys.backend );
         backend_info && !backend_info->supports_fp64 ) {
        throw std::runtime_error( "Backend '" + sys.backend + "' does not support double precision (fp64). "
                                  "Re-run with --precision fp32 (or lower) to use this backend." );
    }
#ifdef PHOENIX_BACKEND_VULKAN
    if ( sys.backend == "vulkan" ) {
        if ( const std::string reason = PHOENIX::VK::refuseFp64Message( sys.cuda_device, {} ); !reason.empty() ) {
            throw std::runtime_error( reason + " Re-run with --precision fp32 (or lower) to use this device." );
        }
    }
#endif
}

/**
 * @brief Parses `--L` and `--N` (and their aliases) and decides whether the SFML window is enabled.
 * A single value applies to both axes.
 * @param[in,out] sys [SystemParameters&] Receives the grid extent and size and `disableRender`.
 * @param[in] argc [int] Argument count.
 * @param[in] argv [char**] Argument vector.
 */
void parseGridClauses( SystemParameters& sys, int argc, char** argv ) {
    int index = 0;
    if ( ( index = PHOENIX::CLIO::findInArgvLast( { "L", "gridlength", "xmax" }, argc, argv, "--" ) ) != -1 ) {
        ++index;
        const bool have_x = index < argc && argv[index][0] != '-';
        if ( have_x ) sys.p.L_x = sys.parseQuantityArg( argv[index], Units::Dim::Length, "L_x" );
        ++index;
        if ( index < argc && argv[index][0] != '-' ) sys.p.L_y = sys.parseQuantityArg( argv[index], Units::Dim::Length, "L_y" );
        else if ( have_x ) sys.p.L_y = sys.p.L_x;
    }

    if ( ( index = PHOENIX::CLIO::findInArgvLast( { "N", "gridsize" }, argc, argv, "--" ) ) != -1 ) {
        ++index;
        const bool have_x = index < argc && argv[index][0] != '-';
        if ( have_x ) sys.p.N_c = (int)PHOENIX::CLIO::getNextInput( argv, argc, "N_c", index );
        if ( index < argc && argv[index][0] != '-' ) sys.p.N_r = (int)PHOENIX::CLIO::getNextInput( argv, argc, "N_r", index );
        else if ( have_x ) sys.p.N_r = sys.p.N_c;
    }
    sys.disableRender = true;
#ifdef SFML_RENDER
    if ( PHOENIX::CLIO::findInArgv( "-nosfml", argc, argv ) == -1 and PHOENIX::CLIO::findInArgv( "-norender", argc, argv ) == -1
         and PHOENIX::CLIO::findInArgv( "-headless", argc, argv ) == -1 )
        sys.disableRender = false;
#endif
}

/**
 * @brief Parses `--imagTime <amplitude>`.
 * @param[in,out] sys [SystemParameters&] Receives `use_imaginary_time` and `imag_time_amplitude`.
 * @param[in] argc [int] Argument count.
 * @param[in] argv [char**] Argument vector.
 */
void parseImagTimeClause( SystemParameters& sys, int argc, char** argv ) {
    int index = 0;
    if ( ( index = PHOENIX::CLIO::findInArgvLast( { "imagTime" }, argc, argv, "--" ) ) != -1 ) {
        ++index;
        if ( index < argc && std::string( argv[index] )[0] != '-' ) {
            sys.use_imaginary_time = true;
            sys.imag_time_amplitude = PHOENIX::CLIO::getNextInput( argv, argc, "imag_time", index );
        } else {
            sys.use_imaginary_time = false;
            PHOENIX::print::warn( "--imagTime requires an amplitude (e.g. `--imagTime 1`); the flag is ignored." );
        }
    }
}

}

void SystemParameters::init( int argc, char** argv ) {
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
    omp_max_threads = cli::defaultOmpThreads();
#ifdef _OPENMP
    omp_set_num_threads( (int)omp_max_threads );
#endif

    if ( PHOENIX::CLIO::findInArgv( "--test-backend-migration", argc, argv ) != -1 )
        test_backend_migration = true;

    if ( PHOENIX::CLIO::findInArgv( "--validate", argc, argv ) != -1 )
        validate_only = true;

    if ( PHOENIX::CLIO::findInArgv( "--test-parse-only", argc, argv ) != -1 )
        test_parse_only = true;

    if ( PHOENIX::CLIO::findInArgv( "--test-runstring-roundtrip", argc, argv ) != -1 )
        test_runstring_roundtrip = true;

    applySystemParameterValues( argc, argv );

    ParameterRegistry::applyParametersFromArgv( *this, argc, argv, true );

    parseTimeClauses( argc, argv );
    const bool output_cadence_given = parseOutputClauses( argc, argv );
    parseFftClause( argc, argv );
    checkFp64Supported( *this );
    parseSolverClause( argc, argv );
    parseGridClauses( *this, argc, argv );
    parseInitRandomClause( argc, argv );
    parseNoiseClause( argc, argv );
    parseImagTimeClause( *this, argc, argv );
    finalizeHistoryZone();
    parseBoundaryClause( argc, argv );

    p.t = 0.0;

    buildEnvelopeRegistry( argc, argv );
    parseEnvelopeSlots( argc, argv );
    parseZoneClauses( argc, argv );

    parseAnalysisClauses( argc, argv, output_cadence_given );

    parseBenchmarkClause( argc, argv );

    if ( PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "-debug", "--debug" }, argc, argv ) != -1 )
        throw std::runtime_error(
            "Flag '--debug' has moved: use '--jit debug [kernels [<glob>]] [path <dir>] [stdout] [cuda]'." );

    parseJitClause( argc, argv );
    parseAutotuneClause( argc, argv );
    parseFilehandlerClause( argc, argv );
    screenshot = cli::parseScreenshotClause( argc, argv );
    parseHarnessClause( argc, argv );
    parseRunsClause( argc, argv );
    parseCompareClause( argc, argv );
    parseTimelineClause( argc, argv );
#if defined(PHOENIX_BACKEND_CUDA) && defined(PHOENIX_BACKEND_VULKAN)
    if ( !backend_explicit && backend == "cuda" && !PHOENIX::CUDA::runtimeAvailable() ) {
        PHOENIX::print::warn( "CUDA runtime not found; using the Vulkan backend." );
        backend = "vulkan";
    }
#endif

    printCapabilities();
}

}
