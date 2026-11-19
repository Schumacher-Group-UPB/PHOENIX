/**
 * @file matrix_io_test.cpp
 * @brief Pins the matrix I/O hub's round-trips, magics, header probe, and format tokens.
 */

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "misc/matrix_io.hpp"

using namespace PHOENIX;
using namespace PHOENIX::Output;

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
    const auto dir = std::filesystem::temp_directory_path() / "phoenix_matrix_io_test";
    std::filesystem::create_directories( dir );
    return dir;
}

/**
 * @brief Builds a 2x3 complex matrix whose payload bytes include the text-mode newline values.
 * The chosen values put 0x0A and 0x0D in the little-endian IEEE payload, so a text-mode
 * write corrupts the file and the test notices.
  * @return [MatrixData] The complex matrix.
 */
static MatrixData makeComplex() {
    MatrixData m;
    m.complex = true;
    m.rows    = 2;
    m.cols    = 3;
    m.cdata = { { 1.0000000000000002, 0.1 }, { -2.5, 0.2 }, { 0.3, -3.25 },
                { 4.0, 0.4 },              { -5.5, 0.5 }, { 0.6, 6.75 } };
    return m;
}

/**
 * @brief Builds a 2x3 real matrix for the round-trip cases.
  * @return [MatrixData] The real matrix.
 */
static MatrixData makeReal() {
    MatrixData m;
    m.complex = false;
    m.rows    = 2;
    m.cols    = 3;
    m.rdata   = { 1.5, -2.25, 0.1, 0.2, 3.75, -4.5 };
    return m;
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
 * @brief Pins that every format round-trips real and complex matrices in memory.
 */
static void testInMemory() {
    std::printf( "-- unit: in-memory round-trip --\n" );
    const MatrixFormat formats[] = { MatrixFormat::Txt, MatrixFormat::Npy, MatrixFormat::Ash };
    for ( MatrixFormat fmt : formats ) {
        const std::string tag = extensionFor( fmt );
        {
            const MatrixData src = makeComplex();
            const auto       bytes = serializeMatrix( fmt, src, -1, "LX 2 LY 2 DX 1 DY 1 TIME 0" );
            MatrixData       back;
            std::string      err;
            CHECK( parseMatrix( fmt, bytes, back, err ), ( "complex " + tag + " parses" ).c_str() );
            CHECK( back.complex && back.rows == 2 && back.cols == 3, ( "complex " + tag + " shape" ).c_str() );
            CHECK( equalComplex( back.cdata, src.cdata ), ( "complex " + tag + " values" ).c_str() );
        }
        {
            const MatrixData src   = makeReal();
            const auto       bytes = serializeMatrix( fmt, src, -1, {} );
            MatrixData       back;
            std::string      err;
            CHECK( parseMatrix( fmt, bytes, back, err ), ( "real " + tag + " parses" ).c_str() );
            CHECK( !back.complex && back.rows == 2 && back.cols == 3, ( "real " + tag + " shape" ).c_str() );
            CHECK( equalReal( back.rdata, src.rdata ), ( "real " + tag + " values" ).c_str() );
        }
    }
}

/**
 * @brief Pins the npy and ash magic prefixes and that either parser accepts either container.
 */
static void testMagics() {
    std::printf( "-- unit: binary magics --\n" );
    const MatrixData m = makeComplex();
    const auto       npy = serializeMatrix( MatrixFormat::Npy, m, -1, {} );
    const auto       ash = serializeMatrix( MatrixFormat::Ash, m, -1, {} );
    CHECK( npy.size() > 6 && npy[0] == (char)0x93 && npy[1] == 'N' && npy[5] == 'Y', "npy magic" );
    CHECK( ash.size() > 8 && ash[0] == (char)0x93 && ash[1] == 'P' && ash[7] == 'X', "ash magic" );
    MatrixData a, b;
    std::string err;
    CHECK( parseMatrix( MatrixFormat::Npy, ash, a, err ), "ash accepted by parseMatrix(npy)" );
    CHECK( parseMatrix( MatrixFormat::Ash, npy, b, err ), "npy accepted by parseMatrix(ash)" );
    CHECK( equalComplex( a.cdata, m.cdata ) && equalComplex( b.cdata, m.cdata ), "cross-magic values" );
}

/**
 * @brief Pins that file round-trips survive binary-mode I/O for both dtypes.
 */
static void testFileRoundTrip() {
    std::printf( "-- unit: file round-trip (binary-mode integrity) --\n" );
    const auto dir = testDir();
    const MatrixFormat formats[] = { MatrixFormat::Txt, MatrixFormat::Npy, MatrixFormat::Ash };
    for ( MatrixFormat fmt : formats ) {
        const std::string tag  = extensionFor( fmt );
        const std::string path = ( dir / ( "m." + tag ) ).string();
        std::string       err;

        const MatrixData src = makeComplex();
        CHECK( writeMatrixFile( path, fmt, src, -1, "LX 2 LY 2 DX 1 DY 1 TIME 0.5", err ),
               ( "write complex " + tag ).c_str() );
        MatrixData back;
        CHECK( readMatrixFile( path, back, err ), ( "read complex " + tag ).c_str() );
        CHECK( back.complex && back.rows == 2 && back.cols == 3, ( "file complex " + tag + " shape" ).c_str() );
        CHECK( equalComplex( back.cdata, src.cdata ), ( "file complex " + tag + " values" ).c_str() );

        const MatrixData rsrc = makeReal();
        CHECK( writeMatrixFile( path, fmt, rsrc, -1, {}, err ), ( "write real " + tag ).c_str() );
        CHECK( readMatrixFile( path, back, err ), ( "read real " + tag ).c_str() );
        CHECK( !back.complex && equalReal( back.rdata, rsrc.rdata ), ( "file real " + tag + " values" ).c_str() );
    }
}

/**
 * @brief Pins that the header probe reports shape and complexity without reading the payload.
 */
static void testProbe() {
    std::printf( "-- unit: header probe --\n" );
    const auto dir = testDir();
    const MatrixFormat formats[] = { MatrixFormat::Npy, MatrixFormat::Ash, MatrixFormat::Txt };
    for ( MatrixFormat fmt : formats ) {
        const std::string tag  = extensionFor( fmt );
        const std::string path = ( dir / ( "probe." + tag ) ).string();
        std::string       err;
        CHECK( writeMatrixFile( path, fmt, makeComplex(), -1, {}, err ), ( "probe write " + tag ).c_str() );
        MatrixProbe probe;
        CHECK( probeMatrixFile( path, probe, err ), ( "probe " + tag ).c_str() );
        CHECK( probe.rows == 2 && probe.cols == 3, ( "probe " + tag + " shape" ).c_str() );
        if ( fmt != MatrixFormat::Txt )
            CHECK( probe.complex, ( "probe " + tag + " complex" ).c_str() );
    }
}

/**
 * @brief Pins the accepted format tokens and the rejection of the retired MATLAB container.
 */
static void testFormatNames() {
    std::printf( "-- unit: format tokens --\n" );
    MatrixFormat f;
    CHECK( parseFormatToken( "numpy", f ) && f == MatrixFormat::Npy, "numpy alias" );
    CHECK( parseFormatToken( "ash", f ) && f == MatrixFormat::Ash, "ash token" );
    CHECK( parseFormatToken( "phoenix", f ) && f == MatrixFormat::Ash, "phoenix alias" );
    CHECK( parseFormatToken( "text", f ) && f == MatrixFormat::Txt, "text alias" );
    CHECK( !parseFormatToken( "mat", f ), "mat rejected" );
    CHECK( !parseFormatToken( "matlab", f ), "matlab rejected" );
    CHECK( !parseFormatToken( "", f ), "empty rejected" );
}

/**
 * @brief Pins that the accessor and pointer serializers are byte-identical to the MatrixData forms.
 */
static void testFastSerializers() {
    std::printf( "-- unit: fast serializers --\n" );
    const MatrixData c = makeComplex();
    const auto       c_md = serializeTextMatrix( c, -1, "LX 2 LY 2 DX 1 DY 1 TIME 0" );
    const auto       c_direct = serializeTextMatrixComplex(
        c.rows, c.cols, -1, "LX 2 LY 2 DX 1 DY 1 TIME 0",
        [&]( std::size_t i, std::size_t j ) -> const Type::complex& { return c.cdata[i * c.cols + j]; } );
    CHECK( c_md == c_direct, "complex text accessor == MatrixData" );

    const MatrixData r = makeReal();
    const auto       r_md = serializeTextMatrix( r, -1, {} );
    const auto       r_direct = serializeTextMatrixReal(
        r.rows, r.cols, -1, {}, [&]( std::size_t i, std::size_t j ) { return r.rdata[i * r.cols + j]; } );
    CHECK( r_md == r_direct, "real text accessor == MatrixData" );

    CHECK( serialize_binary_ptr( c.cdata.data(), c.rows, c.cols, "PHOENIX" ) ==
               serialize_binary( c.cdata, c.rows, c.cols, "PHOENIX" ),
           "complex binary ptr == vector" );
    CHECK( serialize_binary_ptr( r.rdata.data(), r.rows, r.cols, "NUMPY" ) ==
               serialize_binary( r.rdata, r.rows, r.cols, "NUMPY" ),
           "real binary ptr == vector" );
}

/**
 * @brief Pins that the text and binary containers decode to the same values.
 */
static void testBinaryTextEquivalence() {
    std::printf( "-- unit: binary<->text value equivalence --\n" );
    const MatrixData src = makeComplex();
    for ( MatrixFormat fmt : { MatrixFormat::Txt, MatrixFormat::Ash } ) {
        const auto  bytes = serializeMatrix( fmt, src, -1, "LX 2 LY 2 DX 1 DY 1 TIME 0.5" );
        MatrixData  back;
        std::string err;
        CHECK( parseMatrix( fmt, bytes, back, err ), "parse for equivalence" );
        CHECK( back.complex && back.rows == src.rows && back.cols == src.cols, "equivalence shape" );
        CHECK( equalComplex( back.cdata, src.cdata ), "txt/ash values equal" );
    }
}

/**
 * @brief Pins that the text format round-trips denormals, signed zero, and edge magnitudes exactly.
 */
static void testPrecisionRoundTrip() {
    std::printf( "-- unit: full-precision text round-trip --\n" );
    MatrixData m;
    m.complex = false;
    m.rows    = 1;
    m.cols    = 7;
    m.rdata   = { 0.0, -0.0, 0.1, 1.0 / 3.0, 1e-300, 1.2345678901234567, -9.87e299 };
    const auto bytes = serializeMatrix( MatrixFormat::Txt, m, -1, {} );
    MatrixData back;
    std::string err;
    CHECK( parseMatrix( MatrixFormat::Txt, bytes, back, err ), "precision parse" );
    CHECK( equalReal( back.rdata, m.rdata ), "full precision round-trips exactly" );
}

/**
 * @brief Runs every matrix I/O case and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testInMemory();
    testMagics();
    testFileRoundTrip();
    testProbe();
    testFormatNames();
    testFastSerializers();
    testBinaryTextEquivalence();
    testPrecisionRoundTrip();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL MATRIX IO CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
