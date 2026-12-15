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
 * @brief Builds a patch set with two blocks on two levels and recognisable values.
 * @param[in] seed [double] Offset added to every value, so two sets differ.
 * @return [Output::PatchSet] The set.
 */
static Output::PatchSet sampleSet( double seed ) {
    Output::PatchSet set;
    set.t = 2.25;
    const std::size_t sizes[2][2] = { { 5, 3 }, { 4, 6 } };
    for ( int k = 0; k < 2; ++k ) {
        Output::PatchBlock b;
        b.level = k + 1;
        b.zone  = k;
        b.bx0 = -3 + k;
        b.by0 = 4;
        b.bx1 = 10 + k;
        b.by1 = 12;
        b.gx0 = -6 + k;
        b.gy0 = 8;
        b.w   = sizes[k][0];
        b.h   = sizes[k][1];
        b.dx  = 0.25 / ( k + 1 );
        b.dy  = 0.5 / ( k + 1 );
        b.x_origin = -1.5 + k;
        b.y_origin = 0.125;
        for ( std::size_t i = 0; i < b.w * b.h; ++i ) b.data.emplace_back( seed + 0.5 * double( i ), -seed - 0.25 * double( i ) );
        set.blocks.push_back( std::move( b ) );
    }
    return set;
}

/**
 * @brief Compares two patch sets, metadata and values.
 * @param[in] a [const Output::PatchSet&] First set.
 * @param[in] b [const Output::PatchSet&] Second set.
 * @return [bool] True when time, every block field and every value are equal.
 */
static bool equalSets( const Output::PatchSet& a, const Output::PatchSet& b ) {
    if ( a.t != b.t || a.blocks.size() != b.blocks.size() ) return false;
    for ( std::size_t i = 0; i < a.blocks.size(); ++i ) {
        const Output::PatchBlock &x = a.blocks[i], &y = b.blocks[i];
        if ( x.level != y.level || x.zone != y.zone || x.bx0 != y.bx0 || x.by0 != y.by0 || x.bx1 != y.bx1 || x.by1 != y.by1 || x.gx0 != y.gx0 || x.gy0 != y.gy0 ||
             x.w != y.w || x.h != y.h || x.dx != y.dx || x.dy != y.dy || x.x_origin != y.x_origin || x.y_origin != y.y_origin || !equalComplex( x.data, y.data ) )
            return false;
    }
    return true;
}

/**
 * @brief Pins the refinement-zone level cores: the patch NPZ reader inverts the writer, and a project and a snapshot inside it carry their cores and zone list through save and load.
 */
static void testPatches() {
    std::printf( "-- unit: refinement-zone level cores in projects and snapshots --\n" );
    const auto dir = testDir();

    const Output::PatchSet set = sampleSet( 1.0 );
    Output::PatchSet       parsed;
    std::string            err;
    CHECK( Output::parsePatchesNpz( Output::serializePatchesNpz( set ), parsed, err ), ( "parse patch npz: " + err ).c_str() );
    CHECK( equalSets( set, parsed ), "patch npz round-trip is exact" );
    std::vector<char> truncated = Output::serializePatchesNpz( set );
    truncated.resize( truncated.size() / 2 );
    CHECK( !Output::parsePatchesNpz( truncated, parsed, err ), "a truncated patch archive is refused" );

    for ( const char* fmt : { "npy", "txt" } ) {
        const std::string path = ( dir / ( std::string( "patches_" ) + fmt + ".phoenix" ) ).string();
        PhoenixSaveData   d    = baseSave( PhoenixProfile::Full );
        d.matrix_format        = fmt;
        d.runstring += "--zone x2 cells 3 4 10 12\n";
        d.patches.push_back( PhoenixPatches{ "psi", sampleSet( 1.0 ) } );
        d.patches.push_back( PhoenixPatches{ "nR", sampleSet( 7.0 ) } );
        PhoenixSnapshot snap;
        snap.id      = "snap0";
        snap.label   = "t = 1";
        snap.time    = 1.0;
        snap.N_c     = 4;
        snap.N_r     = 3;
        snap.zones   = "x2 cells 3 4 10 12";
        snap.patches = { PhoenixPatches{ "psi", sampleSet( 3.0 ) } };
        d.snapshots.push_back( snap );

        CHECK( PhoenixProject::save( path, d, err ), ( std::string( "save patches " ) + fmt + ": " + err ).c_str() );
        PhoenixLoadData out;
        CHECK( PhoenixProject::load( path, out, err ), ( std::string( "load patches " ) + fmt + ": " + err ).c_str() );
        CHECK( out.config_runstring == d.runstring, "the zone clause survives in the runstring" );
        CHECK( out.manifest.patches == std::vector<std::string>( { "psi", "nR" } ), "manifest lists the level cores" );
        CHECK( out.patches.size() == 2 && out.patches[0].name == "psi" && equalSets( out.patches[0].set, sampleSet( 1.0 ) ) && out.patches[1].name == "nR" &&
                   equalSets( out.patches[1].set, sampleSet( 7.0 ) ),
               "project level cores restored exactly" );
        CHECK( out.snapshots.size() == 1 && out.snapshots[0].zones == snap.zones && out.snapshots[0].patches.size() == 1 &&
                   equalSets( out.snapshots[0].patches[0].set, sampleSet( 3.0 ) ),
               "snapshot zone list and level cores restored exactly" );
    }

    const std::string cfg = ( dir / "patches_cfg.phoenix" ).string();
    PhoenixSaveData   d   = baseSave( PhoenixProfile::ConfigOnly );
    d.patches.push_back( PhoenixPatches{ "psi", sampleSet( 1.0 ) } );
    CHECK( PhoenixProject::save( cfg, d, err ), "save config-only with cores" );
    PhoenixLoadData out;
    CHECK( PhoenixProject::load( cfg, out, err ) && out.patches.empty() && out.manifest.patches.empty(), "config-only carries no level cores" );

    const std::string plain = ( dir / "patches_none.phoenix" ).string();
    CHECK( PhoenixProject::save( plain, baseSave( PhoenixProfile::ConfigState ), err ), "save without cores" );
    CHECK( PhoenixProject::load( plain, out, err ) && out.patches.empty(), "a project without zones has no level cores" );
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
    testPatches();
    testConfigOnlyHonesty();
    testSystemDefinition();
    testReadConfigRunstringAndManifest();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL PHOENIX PROJECT CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
