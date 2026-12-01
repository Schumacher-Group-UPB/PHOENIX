/**
 * @file parser_test_main.cpp
 * @brief Driver of the DSL parser, emitter and kernel-binding checks.
 *
 * Host-only groups run first. The device round-trips then run once per backend present (CUDA through
 * slangc and NVRTC, Vulkan through slangc and a compute pipeline); a backend that is not built or has no
 * device is skipped with a note. Passing `cuda` or `vulkan` as an argument restricts the device groups
 * to that backend. The check counter shared by all groups lives here.
 */

#include "parser_tests.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <vector>

int g_failures = 0;
int g_checks   = 0;
const char* g_device_label = "host";

#ifdef PHOENIX_BACKEND_CUDA
/**
 * @brief Runs the checks that compare against hand-written CUDA and so have no other backend's equivalent.
 * @param[in,out] dev [CudaTestDevice&] The CUDA test device.
 */
static void runCudaOnlyGroups( CudaTestDevice& dev ) {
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
}
#endif

/**
 * @brief Runs every backend-neutral device group on one backend.
 * @param[in,out] dev [TestDevice&] The backend to test.
 */
static void runDeviceGroups( TestDevice& dev ) {
    devicePreludeComplex( dev );
    devicePreludeSpectral( dev );
    devicePreludeMath( dev );
    devicePreludeRng( dev );
    deviceEnvelopeChain( dev );
    roundTripGpScalarHost( dev, 96, 4 );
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
    roundTripHalo( dev );
    roundTripHaloWalls( dev );
    roundTripSpectralExtend( dev );
}

/**
 * @brief Runs all device groups on @p dev, counting an escaped exception as a failure.
 * @param[in,out] dev [TestDevice&] The backend to test.
 * @param[in] backend [const char*] Short backend name used in failure reports.
 */
static void runBackend( TestDevice& dev, const char* backend ) {
    const std::string label = dev.label();
    g_device_label = backend;
    std::printf( "\n=== device groups on %s ===\n", label.c_str() );
    try {
#ifdef PHOENIX_BACKEND_CUDA
        if ( auto* cuda = dynamic_cast<CudaTestDevice*>( &dev ) ) runCudaOnlyGroups( *cuda );
#endif
        runDeviceGroups( dev );
    } catch ( const std::exception& e ) {
        ++g_failures;
        std::printf( "FAIL [%s]: exception: %s\n", backend, e.what() );
    }
    g_device_label = "host";
}

/**
 * @brief Runs the host-only unit checks, then the device round-trips on each backend present.
 * @param[in] argc [int] Number of command-line tokens, including the program name.
 * @param[in,out] argv [char**] Command-line tokens; argv[0] is the program name, any further token names a backend (`cuda` or `vulkan`) to restrict the device groups to.
 * @return [int] 0 when every check passed, 1 otherwise.
 */
int main( int argc, char** argv ) {
    setvbuf( stdout, nullptr, _IONBF, 0 );
    const std::vector<std::string> only( argv + 1, argv + argc );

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
    unitHaloMapSpans();

    const struct {
        const char* name;
        std::unique_ptr<TestDevice> ( *make )();
    } backends[] = { { "cuda", makeCudaTestDevice }, { "vulkan", makeVulkanTestDevice } };
    int ran = 0;
    for ( const auto& backend : backends ) {
        if ( !only.empty() && std::find( only.begin(), only.end(), backend.name ) == only.end() ) continue;
        std::unique_ptr<TestDevice> dev;
        try {
            dev = backend.make();
        } catch ( const std::exception& e ) {
            std::printf( "\nskipping %s device groups: %s\n", backend.name, e.what() );
            continue;
        }
        if ( !dev ) {
            std::printf( "\nskipping %s device groups: backend not built or no device available\n", backend.name );
            continue;
        }
        runBackend( *dev, backend.name );
        ++ran;
    }
    if ( ran == 0 ) std::printf( "\nno device backend available: host-only checks ran\n" );

    std::printf( "\n%d/%d checks passed.\n", g_checks - g_failures, g_checks );
    if ( g_failures == 0 )
        std::printf( "ALL PARSER CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
