/**
 * @file phoenix_project_test.cpp
 * @brief Pins the .phoenix project container's round-trips, manifest honesty, and schema checks.
 */

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "system/phoenix_project.hpp"

using namespace PHOENIX;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK( cond, msg )                                              \
    do {                                                                \
        ++g_checks;                                                     \
        if ( !( cond ) ) {                                              \
            ++g_failures;                                               \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                               \
    } while ( 0 )

/**
 * @brief Returns the scratch directory the container cases write into.
  * @return [std::filesystem::path] Path of the scratch directory.
 */
static std::filesystem::path testDir() {
    const auto dir = std::filesystem::temp_directory_path() / "phoenix_project_test";
    std::filesystem::create_directories( dir );
    return dir;
}

/**
 * @brief Builds 12 complex samples with a recognisable ramp.
  * @return [std::vector<Type::complex>] The 12 samples.
 */
static std::vector<Type::complex> sampleComplex() {
    std::vector<Type::complex> v( 12 );
    for ( int i = 0; i < 12; ++i ) v[(std::size_t)i] = Type::complex( 0.5 * i, -0.25 * i );
    return v;
}

/**
 * @brief Builds 12 real samples with a recognisable ramp.
  * @return [std::vector<Type::real>] The 12 samples.
 */
static std::vector<Type::real> sampleReal() {
    std::vector<Type::real> v( 12 );
    for ( int i = 0; i < 12; ++i ) v[(std::size_t)i] = 1.5 * i - 3.0;
    return v;
}

/**
 * @brief Fills a save record with the run configuration every profile shares.
 * @param[in] profile [PhoenixProfile] Project profile the record is filled for.
  * @return [PhoenixSaveData] The populated save record.
 */
static PhoenixSaveData baseSave( PhoenixProfile profile ) {
    PhoenixSaveData d;
    d.profile          = profile;
    d.runstring        = "--N 4 3\n--L 20 15\n--time 5\n--path \"C:\\a b\\out\"\n";
    d.precision        = "fp64";
    d.backend          = "cuda";
    d.iterator         = "RK4";
    d.execution_mode   = "fused";
    d.N                = { 4, 3 };
    d.L                = { 20.0, 15.0 };
    d.subgrids         = { 1, 1 };
    d.boundary         = { "zero", "zero" };
    d.rng_engine       = "philox";
    d.rng_seed         = 42;
    d.rng_step         = 150;
    d.has_state        = true;
    d.t                = 1.5;
    d.dt               = 0.01;
    d.iteration        = 150;
    d.matrix_format    = "npy";
    return d;
}

/**
 * @brief Compares two complex vectors element-wise.
 * @param[in] a [const std::vector<Type::complex>&] First vector.
 * @param[in] b [const std::vector<Type::complex>&] Second vector.
  * @return [bool] True when the sizes match and every element is equal.
 */
static bool equalComplex( const std::vector<Type::complex>& a, const std::vector<Type::complex>& b ) {
    if ( a.size() != b.size() ) return false;
    for ( std::size_t i = 0; i < a.size(); ++i )
        if ( a[i] != b[i] ) return false;
    return true;
}

/**
 * @brief Compares two real vectors element-wise.
 * @param[in] a [const std::vector<Type::real>&] First vector.
 * @param[in] b [const std::vector<Type::real>&] Second vector.
  * @return [bool] True when the sizes match and every element is equal.
 */
static bool equalReal( const std::vector<Type::real>& a, const std::vector<Type::real>& b ) {
    if ( a.size() != b.size() ) return false;
    for ( std::size_t i = 0; i < a.size(); ++i )
        if ( a[i] != b[i] ) return false;
    return true;
}

/**
 * @brief Pins that every matrix container round-trips config plus state through save and load.
 */
static void testRoundTrip() {
    std::printf( "-- unit: config+state round-trip (all matrix containers) --\n" );
    const auto dir = testDir();
    for ( const char* fmt : { "npy", "ash", "txt" } ) {
        const std::string path = ( dir / ( std::string( "rt_" ) + fmt + ".phoenix" ) ).string();

        PhoenixSaveData d = baseSave( PhoenixProfile::ConfigState );
        d.matrix_format   = fmt;
        PhoenixMatrix cm;
        cm.name         = "psi";
        cm.rows         = 3;
        cm.cols         = 4;
        cm.is_complex   = true;
        cm.complex_data = sampleComplex();
        d.matrices.push_back( cm );
        PhoenixMatrix rm;
        rm.name      = "n";
        rm.rows      = 3;
        rm.cols      = 4;
        rm.is_complex = false;
        rm.real_data  = sampleReal();
        d.matrices.push_back( rm );

        std::string err;
        CHECK( PhoenixProject::save( path, d, err ), ( std::string( "save " ) + fmt ).c_str() );

        PhoenixLoadData out;
        CHECK( PhoenixProject::load( path, out, err ), ( std::string( "load " ) + fmt + ": " + err ).c_str() );
        CHECK( out.ok, "load ok" );
        CHECK( out.manifest.matrix_format == fmt, "matrix_format recorded" );
        CHECK( out.manifest.execution_mode == "fused", "execution_mode recorded" );
        CHECK( out.state.present && out.state.t == 1.5 && out.state.iteration == 150 &&
                   out.state.rng_step == 150,
               "state restored" );
        CHECK( out.matrices.size() == 2, "two matrices restored" );
        if ( out.matrices.size() == 2 ) {
            CHECK( out.matrices[0].name == "psi" && out.matrices[0].is_complex &&
                       out.matrices[0].rows == 3 && out.matrices[0].cols == 4,
                   "complex shape" );
            CHECK( equalComplex( out.matrices[0].complex_data, cm.complex_data ), "complex values" );
            CHECK( out.matrices[1].name == "n" && !out.matrices[1].is_complex, "real shape" );
            CHECK( equalReal( out.matrices[1].real_data, rm.real_data ), "real values" );
        }
    }
}

/**
 * @brief Pins that a config-only save carries no state and no matrices.
 */
static void testConfigOnlyHonesty() {
    std::printf( "-- unit: config-only writes no state/matrices (manifest honesty) --\n" );
    const auto dir  = testDir();
    const auto path = ( dir / "cfg.phoenix" ).string();

    PhoenixSaveData d = baseSave( PhoenixProfile::ConfigOnly );
    PhoenixMatrix  m;
    m.name         = "psi";
    m.rows         = 3;
    m.cols         = 4;
    m.is_complex   = true;
    m.complex_data = sampleComplex();
    d.matrices.push_back( m );

    std::string err;
    CHECK( PhoenixProject::save( path, d, err ), "save config-only" );

    PhoenixLoadData out;
    CHECK( PhoenixProject::load( path, out, err ), "load config-only" );
    CHECK( out.manifest.profile == "config-only", "profile" );
    CHECK( out.matrices.empty(), "no matrices loaded" );
    CHECK( !out.state.present, "no state loaded" );
    CHECK( out.manifest.matrices.empty(), "manifest lists no matrices" );
}

/**
 * @brief Pins that the embedded system definition round-trips and its hash matches the text.
 * The FNV-1a expectations are shared with the Python client's hash_system(); changing one side
 * without the other breaks project compatibility.
 */
static void testSystemDefinition() {
    std::printf( "-- unit: embedded system definition + hash --\n" );
    const auto   dir  = testDir();
    const auto   path = ( dir / "sys.phoenix" ).string();
    const std::string text = "-- System --\nname : gpscalar\nversion : 1\n";

    PhoenixSaveData d = baseSave( PhoenixProfile::ConfigOnly );
    d.system_name       = "gpscalar";
    d.system_definition = text;

    std::string err;
    CHECK( PhoenixProject::save( path, d, err ), "save with system definition" );

    PhoenixLoadData out;
    CHECK( PhoenixProject::load( path, out, err ), "load with system definition" );
    CHECK( out.system_name == "gpscalar", "system name" );
    CHECK( out.system_definition == text, "system text" );
    CHECK( out.manifest.system_hash == PhoenixProject::hashSystem( text ), "system hash matches text" );
    CHECK( out.manifest.has_system_definition, "manifest marks definition present" );

    std::string name, text_out, rerr;
    CHECK( PhoenixProject::readSystemDefinition( path, name, text_out, rerr ), "readSystemDefinition" );
    CHECK( name == "gpscalar" && text_out == text, "readSystemDefinition content" );

    CHECK( PhoenixProject::hashSystem( "" ) == "cbf29ce484222325", "fnv empty" );
    CHECK( PhoenixProject::hashSystem( "a" ) == "af63dc4c8601ec8c", "fnv a" );
}

/**
 * @brief Pins the lightweight readers for the runstring and the manifest.
 */
static void testReadConfigRunstringAndManifest() {
    std::printf( "-- unit: lightweight readers --\n" );
    const auto   dir  = testDir();
    const auto   path = ( dir / "light.phoenix" ).string();
    PhoenixSaveData d   = baseSave( PhoenixProfile::ConfigState );
    d.runstring         = "--N 4 3\n--time 7\n";
    std::string err;
    CHECK( PhoenixProject::save( path, d, err ), "save light" );

    std::string rs;
    CHECK( PhoenixProject::readConfigRunstring( path, rs, err ), "readConfigRunstring" );
    CHECK( rs == d.runstring, "runstring exact" );

    PhoenixManifest mf;
    CHECK( PhoenixProject::readManifest( path, mf, err ), "readManifest" );
    CHECK( mf.profile == "config+state" && mf.execution_mode == "fused", "manifest fields" );
}

/**
 * @brief Runs every project-container case and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testRoundTrip();
    testConfigOnlyHonesty();
    testSystemDefinition();
    testReadConfigRunstringAndManifest();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL PHOENIX PROJECT CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
