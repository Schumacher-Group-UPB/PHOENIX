/**
 * @file parser_test_main.cpp
 * @brief Driver of the DSL parser, emitter and kernel-binding checks.
 *
 * Host-only groups run first; on a CUDA build the device round-trips follow, each emitted kernel
 * going through slangc and NVRTC. The check counter shared by all groups lives here.
 */

#include "parser_tests.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dsl/emitter.hpp"
#include "dsl/fused_emitter.hpp"
#include "dsl/jit_cache.hpp"
#include "dsl/kernel_args.hpp"
#include "dsl/parser.hpp"
#include "dsl/slang_frontend.hpp"
#include "dsl/stencil_emitter.hpp"
#include "dsl/substitution.hpp"
#include "dsl/summation_emitter.hpp"
#include "backend/device_arguments.hpp"
#include "backend/reduce_types.hpp"
#include "solver/iterator/step_plan.hpp"
#include "solver/subgrid_geometry.hpp"
#include "system/definition/system_document.hpp"
#include "system/definition/kernel_binding.hpp"
#include "systems_gen.hpp"
#ifdef PHOENIX_BACKEND_CUDA
    #include "backend/cuda/jit_compiler.hpp"
    #include "backend/cuda/nvrtc/nvrtc.hpp"
#endif

int g_failures = 0;
int g_checks   = 0;

/**
 * @brief Runs the host-only unit checks, then the device round-trips on a CUDA build.
 * @param[in] argc [int] Number of command-line tokens, including the program name.
 * @param[in,out] argv [char**] Command-line tokens; argv[0] is the program name.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main( int argc, char** argv ) {
    setvbuf( stdout, nullptr, _IONBF, 0 );
    (void)argc;
    (void)argv;

    std::printf( "PHOENIX DSL parser + skeleton round-trip test\n\n" );

    unitParser();
    unitPrecision();
    unitBakeLiterals();
    unitSubstitution();
    unitFlagDefines();
    unitBackendSections();
    unitSummation();
    unitSummationHook();
    unitDeviceArguments();
    unitJitCache();
    unitStencilEmitter();
    unitStencilHalo();
    unitStencilBinding();
    unitSsfmAuto();
    unitDocumentKernel();
    unitFusedEmitter();

#ifdef PHOENIX_BACKEND_CUDA
    try {
        Device dev;
        dev.init();

        const std::string dsl = readFile( std::string( PHOENIX_FIXTURES_DIR ) + "/gp_scalar.dsl" );
        CHECK( !dsl.empty(), "gp_scalar.dsl readable" );

        PHOENIX::DSL::EmitConfig cfg;
        cfg.kernel_name = "gp_scalar";
        cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
        cfg.geometry = { 256, 256, 1, 0, 258 };
        const PHOENIX::DSL::DslKernel k_unbaked = PHOENIX::DSL::emitKernel( dsl, "gp_scalar", cfg );
        std::printf( "\n--- debug report (unbaked) ---\n%s\n", PHOENIX::DSL::debugReport( k_unbaked ).c_str() );

        PHOENIX::DSL::EmitConfig cfg_baked = cfg;
        cfg_baked.bake_set = { { "m_eff_scaled", "1.0" }, { "m2_over_dx2_p_dy2", "-0.5" },
                               { "one_over_dy2", "1.0" }, { "one_over_dx2", "1.0" },
                               { "one_over_h_bar_s", "1.0" }, { "g_c", "3e-06" }, { "gamma_c", "0.15" } };
        const PHOENIX::DSL::DslKernel k_baked = PHOENIX::DSL::emitKernel( dsl, "gp_scalar", cfg_baked );

        roundTripGpScalar( dev, k_unbaked, k_baked, 256 );
        roundTripGpScalarCh( dev, 96, 4 );
        roundTripSummationAot( dev, 96, 4 );
        roundTripSummationStageOffset( dev, 96 );

        roundTripSummation( dev, 256 );
        roundTripSummationVectorized( dev, 96 );
        roundTripDatatypeSmoke( dev );
        roundTripDeviceArguments( dev );
        emitCompileUtilityKernels( dev );
        compileDocumentKernels( dev );
        compileFusedKernels( dev );
        roundTripStencils( dev );
        roundTripStridedReduce( dev );
        roundTripFusedStats( dev );
        unitHaloMapSpans();
        roundTripHalo( dev );
    } catch ( const std::exception& e ) {
        ++g_failures;
        std::printf( "FAIL: exception: %s\n", e.what() );
    }
#endif

    std::printf( "\n%d/%d checks passed.\n", g_checks - g_failures, g_checks );
    if ( g_failures == 0 )
        std::printf( "ALL PARSER CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
