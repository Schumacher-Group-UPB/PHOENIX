/**
 * @file matrix_init_test.cpp
 * @brief Pins the layered matrix initialization and the file read plus grid resampling behind it.
 */

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "misc/simple_binary.hpp"
#include "system/definition/matrix_init.hpp"

using namespace PHOENIX;
using namespace PHOENIX::System;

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
 * @brief Returns the scratch directory the file-backed cases write into.
  * @return [std::filesystem::path] Path of the scratch directory.
 */
static std::filesystem::path testDir() {
    const auto dir = std::filesystem::temp_directory_path() / "phoenix_matrix_init_test";
    std::filesystem::create_directories( dir );
    return dir;
}

/**
 * @brief Pins that a default layer fills its value and an empty layer zero-fills over it.
 */
static void testDefaultAndEmpty() {
    std::printf( "-- unit: default/empty layers --\n" );
    std::vector<Type::real> real( 4, 0.0 );
    std::vector<InitLayer> layers;
    layers.push_back( InitLayer{ InitKind::Default, "2.5", "", 0 } );
    layers.push_back( InitLayer{ InitKind::Empty, "", "", 0 } );
    MatrixBufferView view{ false, nullptr, real.data(), real.size() };
    InitLayerContext ctx;
    std::string err;
    CHECK( applyInitLayers( layers, view, ctx, err ), "default+empty applies" );
    for ( double v : real ) CHECK( v == 0.0, "empty zero-fills after default" );

    std::vector<InitLayer> only_default;
    only_default.push_back( InitLayer{ InitKind::Default, "3.25", "", 0 } );
    CHECK( applyInitLayers( only_default, view, ctx, err ), "default applies" );
    for ( double v : real ) CHECK( v == 3.25, "default fills value" );
}

/**
 * @brief Pins that a copy layer overwrites what an envelope layer wrote.
 */
static void testCopyAndEnvelope() {
    std::printf( "-- unit: copy/envelope layers --\n" );
    std::vector<Type::complex> src( 3, Type::complex( 1.0, -1.0 ) );
    std::vector<Type::complex> dst( 3, Type::complex( 0, 0 ) );

    InitLayerContext ctx;
    ctx.source = [&]( const std::string& name, MatrixBufferView& out, std::string& ) {
        if ( name != "initial" ) return false;
        out = MatrixBufferView{ true, src.data(), nullptr, src.size() };
        return true;
    };
    ctx.envelope = []( const std::string& slot, MatrixBufferView out, std::string& ) {
        if ( slot != "env" ) return false;
        for ( std::size_t i = 0; i < out.count; ++i ) out.cptr[i] = Type::complex( 7.0, 0.0 );
        return true;
    };

    std::vector<InitLayer> layers = {
        { InitKind::Envelope, "env", "", 0 },
        { InitKind::Copy, "initial", "", 0 },
    };
    MatrixBufferView view{ true, dst.data(), nullptr, dst.size() };
    std::string err;
    CHECK( applyInitLayers( layers, view, ctx, err ), "envelope+copy applies" );
    for ( auto v : dst ) CHECK( v == Type::complex( 1.0, -1.0 ), "copy overwrote the envelope" );
}

/**
 * @brief Pins that the random layer is seed-reproducible and seed-sensitive.
 */
static void testRandomDeterministic() {
    std::printf( "-- unit: random layer determinism --\n" );
    std::vector<InitLayer> layers = { { InitKind::Random, "gaussian", "", 3 } };
    std::vector<Type::real> a( 8, 0.0 ), b( 8, 0.0 );
    InitLayerContext ctx;
    ctx.seed = 42;
    ctx.random_amplitude = 1.0;
    std::string err;
    CHECK( applyInitLayers( layers, MatrixBufferView{ false, nullptr, a.data(), a.size() }, ctx, err ), "random a" );
    CHECK( applyInitLayers( layers, MatrixBufferView{ false, nullptr, b.data(), b.size() }, ctx, err ), "random b" );
    for ( std::size_t i = 0; i < a.size(); ++i ) CHECK( a[i] == b[i], "same seed reproduces values" );
    bool non_zero = false;
    for ( double v : a ) if ( v != 0.0 ) non_zero = true;
    CHECK( non_zero, "random produced non-zero values" );

    ctx.seed = 43;
    std::vector<Type::real> c( 8, 0.0 );
    CHECK( applyInitLayers( layers, MatrixBufferView{ false, nullptr, c.data(), c.size() }, ctx, err ), "random c" );
    bool differs = false;
    for ( std::size_t i = 0; i < a.size(); ++i ) if ( a[i] != c[i] ) differs = true;
    CHECK( differs, "different seed gives different values" );
}

/**
 * @brief Writes the ASCII matrix format the solver emits.
 * @param[in] p [const std::filesystem::path&] File to write.
 */
static void writeText( const std::filesystem::path& p ) {
    std::ofstream out( p );
    out << "# SIZE 2 2 LX 2 LY 2 DX 1 DY 1 TIME 0\n";
    out << "1 2\n";
    out << "3 4\n";
    out.close();
}

/**
 * @brief Pins ASCII file loading and bilinear resampling, including the exact same-shape copy.
 */
static void testTextReadAndInterpolate() {
    std::printf( "-- unit: text file read + interpolation --\n" );
    const auto path = testDir() / "small.txt";
    writeText( path );

    MatrixFileData data;
    std::string err;
    CHECK( loadMatrixFile( path.string(), data, err ), "text file loads" );
    CHECK( data.rows == 2 && data.cols == 2, "text shape is 2x2" );
    CHECK( !data.complex, "text file is real" );
    CHECK( data.rdata.size() == 4 && data.rdata[0] == 1 && data.rdata[3] == 4, "text values" );

    std::vector<Type::real> same( 4, 0.0 );
    resampleBilinear( data, MatrixBufferView{ false, nullptr, same.data(), same.size() }, 2 );
    CHECK( same[0] == 1 && same[1] == 2 && same[2] == 3 && same[3] == 4, "same-shape copy exact" );

    std::vector<Type::real> big( 16, 0.0 );
    resampleBilinear( data, MatrixBufferView{ false, nullptr, big.data(), big.size() }, 4 );
    CHECK( std::fabs( big[0] - 1.0 ) < 1e-9, "corner (0,0)" );
    CHECK( std::fabs( big[3] - 2.0 ) < 1e-9, "corner (0,3)" );
    CHECK( std::fabs( big[12] - 3.0 ) < 1e-9, "corner (3,0)" );
    CHECK( std::fabs( big[15] - 4.0 ) < 1e-9, "corner (3,3)" );
}

/**
 * @brief Pins the complex npy and ash round-trips through the production writer.
 */
static void testBinaryRoundTrip() {
    std::printf( "-- unit: npy/ash round-trip --\n" );
    const auto dir = testDir();
    std::vector<Type::complex> values = { { 1.0, 0.5 }, { -2.0, 0.25 }, { 0.0, -3.0 }, { 4.0, 1.0 } };

    {
        const auto path = dir / "m.npy";
        std::ofstream out( path, std::ios::binary );
        Output::save_binary( out, "NUMPY", values, 2, 2, true );
        out.close();
        MatrixFileData data;
        std::string err;
        CHECK( loadMatrixFile( path.string(), data, err ), "npy loads" );
        CHECK( data.complex && data.rows == 2 && data.cols == 2, "npy shape/type" );
        CHECK( data.cdata.size() == 4 && data.cdata[0] == values[0] && data.cdata[3] == values[3], "npy values" );
    }
    {
        const auto path = dir / "m.ash";
        std::ofstream out( path, std::ios::binary );
        Output::save_binary( out, "PHOENIX", values, 2, 2, true );
        out.close();
        MatrixFileData data;
        std::string err;
        CHECK( loadMatrixFile( path.string(), data, err ), "ash loads" );
        CHECK( data.complex && data.rows == 2 && data.cols == 2, "ash shape/type" );
        CHECK( data.cdata.size() == 4 && data.cdata[1] == values[1], "ash values" );
    }
}

/**
 * @brief Pins that a file init layer resamples its source onto the target grid.
 */
static void testFileLayerResamples() {
    std::printf( "-- unit: file init layer resamples to the grid --\n" );
    const auto path = testDir() / "layer.txt";
    writeText( path );

    std::vector<Type::real> dst( 16, 0.0 );
    InitLayerContext ctx;
    ctx.N_c = 4;
    ctx.N_r = 4;
    std::vector<InitLayer> layers = { { InitKind::File, path.string(), "", 0 } };
    MatrixBufferView view{ false, nullptr, dst.data(), dst.size() };
    std::string err;
    CHECK( applyInitLayers( layers, view, ctx, err ), "file layer applies" );
    CHECK( std::fabs( dst[0] - 1.0 ) < 1e-9, "file layer resampled corner" );
}

/**
 * @brief Runs every initialization case and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testDefaultAndEmpty();
    testCopyAndEnvelope();
    testRandomDeterministic();
    testTextReadAndInterpolate();
    testBinaryRoundTrip();
    testFileLayerResamples();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL MATRIX INIT CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
