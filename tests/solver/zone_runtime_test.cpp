/**
 * @file zone_runtime_test.cpp
 * @brief Pins the refinement-zone runtime: a periodic nlse2d base with one x2 zone, run fused and sequential, must agree bit
 * for bit and must match the NumPy reference for the base composite and the zone
 * core. A second case runs gpscalar with a vortex, a pump into the reservoir and a pulse with a time profile on an
 * `auto x2` zone: fused equals sequential, the reservoir exists on the level, and the base composite is closer to a uniform run at
 * the finest resolution than the base grid alone.
 * @note Runs the built executable on a GPU (`PHOENIX_TEST_BACKEND`, default `cuda`); the fixtures in
 * tests/solver/zone_runtime_fixtures come from the NumPy reference. Skipped with a notice when the
 * executable or the fixtures are missing or the run produces no output (no device).
 */

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifndef PHOENIX_TEST_EXE
    #define PHOENIX_TEST_EXE "PHOENIX_GUI"
#endif
#ifndef PHOENIX_ZONE_RUNTIME_FIXTURES
    #define PHOENIX_ZONE_RUNTIME_FIXTURES "."
#endif

namespace {

using Complex = std::complex<double>;

constexpr int kRing = 18;           ///< Ring width of RK4 with the five-point stencil.
constexpr int kZoneCells = 18;      ///< Zone side in base cells (cells 10..28).
constexpr double kTolerance = 1e-12; ///< Allowed deviation from the reference relative to its largest modulus.

int g_failures = 0; ///< Number of failed checks.

/**
 * @brief A dense complex field read from an `.npy` file.
 */
struct Field {
    int rows = 0;                ///< Number of rows.
    int cols = 0;                ///< Number of columns.
    std::vector<Complex> values; ///< Row-major samples.
};

/**
 * @brief Records one check.
 * @param[in] ok [bool] Condition that must hold.
 * @param[in] what [const std::string&] Description printed on failure.
 */
void check( bool ok, const std::string& what ) {
    if ( ok ) return;
    ++g_failures;
    std::printf( "FAIL: %s\n", what.c_str() );
}

/**
 * @brief Path of the executable under test.
 * @return [std::filesystem::path] `PHOENIX_TEST_EXE` from the environment, else the build's executable (with `.exe` on Windows).
 */
std::filesystem::path exePath() {
    if ( const char* env = std::getenv( "PHOENIX_TEST_EXE" ) ) return env;
    std::filesystem::path p = PHOENIX_TEST_EXE;
    if ( !std::filesystem::exists( p ) && std::filesystem::exists( p.string() + ".exe" ) ) p = p.string() + ".exe";
    return p;
}

/**
 * @brief Reads a version 1 `.npy` file holding a little-endian complex128 matrix.
 * @param[in] file [const std::filesystem::path&] File to read.
 * @param[out] field [Field&] The parsed matrix.
 * @return [bool] false when the file is missing or not a C-ordered `<c16` matrix.
 */
bool readNpy( const std::filesystem::path& file, Field& field ) {
    std::ifstream in( file, std::ios::binary );
    if ( !in ) return false;
    const std::vector<char> raw( ( std::istreambuf_iterator<char>( in ) ), std::istreambuf_iterator<char>() );
    if ( raw.size() < 10 ) return false;
    const std::size_t header_len = std::uint8_t( raw[8] ) | ( std::size_t( std::uint8_t( raw[9] ) ) << 8 );
    const std::string header( raw.begin() + 10, raw.begin() + 10 + std::ptrdiff_t( header_len ) );
    const std::size_t shape = header.find( "'shape': (" );
    if ( header.find( "<c16" ) == std::string::npos || header.find( "False" ) == std::string::npos || shape == std::string::npos )
        return false;
    if ( std::sscanf( header.c_str() + shape, "'shape': (%d, %d", &field.rows, &field.cols ) != 2 ) return false;
    const std::size_t count = std::size_t( field.rows ) * std::size_t( field.cols );
    if ( raw.size() != 10 + header_len + count * sizeof( Complex ) ) return false;
    field.values.resize( count );
    std::copy( raw.begin() + 10 + std::ptrdiff_t( header_len ), raw.end(), reinterpret_cast<char*>( field.values.data() ) );
    return true;
}

/**
 * @brief Largest absolute difference between two fields of the same shape.
 * @param[in] a [const Field&] First field.
 * @param[in] b [const Field&] Second field.
 * @return [double] max |a - b|, infinity when the shapes differ.
 */
double maxDiff( const Field& a, const Field& b ) {
    if ( a.rows != b.rows || a.cols != b.cols ) return INFINITY;
    double worst = 0.0;
    for ( std::size_t i = 0; i < a.values.size(); ++i ) worst = std::fmax( worst, std::abs( a.values[i] - b.values[i] ) );
    return worst;
}

/**
 * @brief Largest modulus of a field.
 * @param[in] a [const Field&] The field.
 * @return [double] max |a|.
 */
double maxModulus( const Field& a ) {
    double worst = 0.0;
    for ( const Complex& v : a.values ) worst = std::fmax( worst, std::abs( v ) );
    return worst;
}

/**
 * @brief Cuts the zone core out of the level-1 atlas dump (the first block starts at row 0, column 0).
 * @param[in] atlas [const Field&] The atlas.
 * @return [Field] The `36 x 36` core.
 */
Field coreOf( const Field& atlas ) {
    Field core;
    core.rows = core.cols = 2 * kZoneCells;
    for ( int r = 0; r < core.rows; ++r )
        for ( int c = 0; c < core.cols; ++c ) core.values.push_back( atlas.values[std::size_t( r + kRing ) * std::size_t( atlas.cols ) + std::size_t( c + kRing )] );
    return core;
}

/**
 * @brief Runs the tiny zone case in one execution mode.
 * @param[in] mode [const std::string&] `fused` or `sequential`.
 * @param[in] dir [const std::filesystem::path&] Output directory.
 * @param[out] initial [Field&] Base state before the run.
 * @param[out] base [Field&] Base state after 4 steps.
 * @param[out] atlas [Field&] Level-1 atlas after 4 steps.
 * @return [bool] false when the run produced no readable output.
 */
bool simulate( const std::string& mode, const std::filesystem::path& dir, Field& initial, Field& base, Field& atlas ) {
    std::filesystem::remove_all( dir );
    std::filesystem::create_directories( dir );
    const char* backend = std::getenv( "PHOENIX_TEST_BACKEND" );
    const std::string cmd = "\"\"" + exePath().string() + "\" -headless --cli mute --system nlse2d g 1 --N 40 40 --L 19.5 19.5 --boundary periodic" +
                            " --initRandom 1 42 --seed 42 --envelope initial_state 1 add width 8 8 pos 3 -2 --time 0.08 step 0.02" +
                            " --solver rk4 " + mode + " --precision fp64 --backend " + ( backend ? backend : "cuda" ) +
                            " --process output not \"*\" --process output initial psi type npy --process output final psi type npy" +
                            " --zone x2 cells 10 10 28 28 --path \"" + dir.string() + "\" > \"" + ( dir / "run.log" ).string() + "\" 2>&1\"";
    std::system( cmd.c_str() );
    return readNpy( dir / "initial_psi.npy", initial ) && readNpy( dir / "psi.npy", base ) && readNpy( dir / "level1_psi.npy", atlas );
}

/**
 * @brief Runs gpscalar with every envelope kind in one configuration.
 * @param[in] n [int] Cells per axis; the node spacing is `0.5 * 64 / n`.
 * @param[in] steps [int] Number of steps of `dt`.
 * @param[in] dt [double] Time step.
 * @param[in] mode [const std::string&] `fused` or `sequential`.
 * @param[in] zone [const std::string&] Zone clause text, empty for none.
 * @param[in] dir [const std::filesystem::path&] Output directory.
 * @param[in] boundary [const std::string&] Boundary condition; a periodic axis disables plan batching.
 * @param[in] batch [const std::string&] Words appended to the `--solver` clause after the mode (e.g. `nobatch`, `batch 4`), empty for the default.
 * @param[in] inline_pulse [bool] true for the pulse with an `iexp` time profile, which is evaluated inline from `t` and refuses plan batching;
 * false replaces it by a second pump with a separable `gauss` time profile (a temporal amplitude, which batches).
 * @return [bool] false when the run wrote no `psi.npy`. The debug log is in `run.log` of @p dir.
 */
bool runEnvelopeCase( int n, int steps, double dt, const std::string& mode, const std::string& zone, const std::filesystem::path& dir,
                      const std::string& boundary = "periodic", const std::string& batch = "", bool inline_pulse = true ) {
    std::filesystem::remove_all( dir );
    std::filesystem::create_directories( dir );
    const char* backend = std::getenv( "PHOENIX_TEST_BACKEND" );
    const double dx = 0.5 * 64.0 / n;
    const std::string length = std::to_string( dx * ( n - 1 ) );
    const std::string gauss = "exp(-((x-0.37)^2+(y+0.21)^2)/4)";
    const std::string cmd =
        "\"\"" + exePath().string() + "\" -headless --cli mute loglevel debug --system gpscalar --N " + std::to_string( n ) + " " + std::to_string( n ) + " --L " + length + " " + length +
        " --boundary " + boundary + " --envelope initial_state 1 add expr \"(x-0.37)*" + gauss + "\" --envelope initial_state 1 add+complex expr \"(y+0.21)*" + gauss +
        "\" --envelope pump 3 add width 3 3 pos 0.4 -0.2 " +
        ( inline_pulse ? " --envelope pulse 2e-5 add+complex width 3 3 pos 0.5 0 charge 1 time iexp 0.5 0.3 0.2"
                       : " --envelope pump 2 add width 5 5 pos 1 0 time gauss 1.5 0.8 0" ) +
        " --time " + std::to_string( steps * dt ) + " step " + std::to_string( dt ) +
        " --solver rk4 " + mode + " " + batch + " --precision fp64 --backend " + ( backend ? backend : "cuda" ) +
        " --process output not \"*\" --process output final psi type npy --process output final n type npy " + zone + " --path \"" + dir.string() + "\" > \"" +
        ( dir / "run.log" ).string() + "\" 2>&1\"";
    std::system( cmd.c_str() );
    return std::filesystem::exists( dir / "psi.npy" );
}

/**
 * @brief The number of plan re-records the run logged at debug level.
 * @param[in] dir [const std::filesystem::path&] Output directory of the run (its `run.log` is read).
 * @return [int] The count after `Batching:` (it counts changes of the batch length, so 0 means every plan folded one step), -1 when the line is missing.
 */
int batchPlanChanges( const std::filesystem::path& dir ) {
    std::ifstream in( dir / "run.log" );
    const std::string log( ( std::istreambuf_iterator<char>( in ) ), std::istreambuf_iterator<char>() );
    const std::size_t at = log.find( "Batching: " );
    return at == std::string::npos ? -1 : std::atoi( log.c_str() + at + 10 );
}

/**
 * @brief Fourth-order restriction of a periodic field to the grid with half the cells.
 * @param[in] f [const Field&] Field with an even number of rows and columns.
 * @return [Field] `(-1, 9, 9, -1) / 16` per axis over the four children around each coarse cell.
 */
Field restrictO4( const Field& f ) {
    Field out;
    out.rows = f.rows / 2;
    out.cols = f.cols / 2;
    const double w[4] = { -1.0 / 16, 9.0 / 16, 9.0 / 16, -1.0 / 16 };
    for ( int r = 0; r < out.rows; ++r )
        for ( int c = 0; c < out.cols; ++c ) {
            Complex sum = 0.0;
            for ( int a = 0; a < 4; ++a )
                for ( int b = 0; b < 4; ++b )
                    sum += w[a] * w[b] * f.values[std::size_t( ( 2 * r + a - 1 + f.rows ) % f.rows ) * std::size_t( f.cols ) + std::size_t( ( 2 * c + b - 1 + f.cols ) % f.cols )];
            out.values.push_back( sum );
        }
    return out;
}

/**
 * @brief Relative L2 difference of two fields of the same shape.
 * @param[in] a [const Field&] Field under test.
 * @param[in] b [const Field&] Reference.
 * @return [double] `|a - b|_2 / |b|_2`, infinity when the shapes differ.
 */
double relativeL2( const Field& a, const Field& b ) {
    if ( a.rows != b.rows || a.cols != b.cols ) return INFINITY;
    double num = 0.0, den = 0.0;
    for ( std::size_t i = 0; i < a.values.size(); ++i ) {
        num += std::norm( a.values[i] - b.values[i] );
        den += std::norm( b.values[i] );
    }
    return std::sqrt( num / den );
}

/**
 * @brief Envelope case: pump, potential, pulse and vortex on an `auto x2` zone.
 * @param[in] scratch [const std::filesystem::path&] Work directory.
 * @note Skipped with a notice when a run produces no output.
 */
void testEnvelopes( const std::filesystem::path& scratch ) {
    const int n = 64, steps = 50;
    const double dt = 0.02;
    Field zoned[2], atlas[2], reservoir[2], coarse, fine;
    const char* modes[2] = { "fused", "sequential" };
    for ( int i = 0; i < 2; ++i )
        if ( !runEnvelopeCase( n, steps, dt, modes[i], "--zone auto x2", scratch / ( std::string( "env_" ) + modes[i] ) ) ||
             !readNpy( scratch / ( std::string( "env_" ) + modes[i] ) / "psi.npy", zoned[i] ) ||
             !readNpy( scratch / ( std::string( "env_" ) + modes[i] ) / "level1_psi.npy", atlas[i] ) ||
             !readNpy( scratch / ( std::string( "env_" ) + modes[i] ) / "level1_n.npy", reservoir[i] ) ) {
            check( false, std::string( "envelope case: the " ) + modes[i] + " run with zones produced no output" );
            return;
        }
    if ( !runEnvelopeCase( n, steps, dt, "fused", "", scratch / "env_coarse" ) || !readNpy( scratch / "env_coarse" / "psi.npy", coarse ) ||
         !runEnvelopeCase( 2 * n, 4 * steps, dt / 4, "fused", "", scratch / "env_fine" ) || !readNpy( scratch / "env_fine" / "psi.npy", fine ) ) {
        check( false, "envelope case: the reference runs produced no output" );
        return;
    }
    check( maxDiff( zoned[0], zoned[1] ) == 0.0 && maxDiff( atlas[0], atlas[1] ) == 0.0 && maxDiff( reservoir[0], reservoir[1] ) == 0.0,
           "envelopes: fused equals sequential bit for bit (base, atlas, reservoir atlas)" );
    check( maxModulus( reservoir[0] ) > 0.0 && std::isfinite( maxModulus( reservoir[0] ) ), "envelopes: the pump fills the reservoir on the level" );
    const Field reference = restrictO4( fine );
    const double error_coarse = relativeL2( coarse, reference ), error_zoned = relativeL2( zoned[0], reference );
    std::printf( "envelope case: base error against the uniform fine run: no zones %.3e, zones %.3e\n", error_coarse, error_zoned );
    check( error_zoned < 0.5 * error_coarse, "envelopes: the zoned base is at least twice as close to the uniform fine run as the base grid alone" );
}

/**
 * @brief Batching case: supersteps folded into one plan give the bits of single-superstep plans.
 * @param[in] scratch [const std::filesystem::path&] Work directory.
 * @note Runs gpscalar with a pump with a separable time profile (a temporal amplitude on the x4 level; an inline `iexp` pulse would refuse batching) and an `auto x4`
 * zone on a `zero` boundary (the one that lets the base path batch), 25 steps so that `batch 4` ends with a short batch, once with `nobatch`, `batch 4` and `batch 3`,
 * in both execution modes. The debug log must show that the batched runs recorded a batch and the `nobatch` run did not. A run without output fails the case.
 */
void testBatching( const std::filesystem::path& scratch ) {
    const int n = 64, steps = 25;
    const double dt = 0.02;
    const char* modes[2] = { "fused", "sequential" };
    const char* batches[3] = { "nobatch", "batch 4", "batch 3" };
    for ( const char* mode : modes ) {
        Field base[3], atlas[3], reservoir[3];
        for ( int i = 0; i < 3; ++i ) {
            const std::filesystem::path dir = scratch / ( std::string( "batch_" ) + mode + "_" + std::to_string( i ) );
            if ( !runEnvelopeCase( n, steps, dt, mode, "--zone auto x4", dir, "zero", batches[i], false ) || !readNpy( dir / "psi.npy", base[i] ) ||
                 !readNpy( dir / "level1_psi.npy", atlas[i] ) || !readNpy( dir / "level1_n.npy", reservoir[i] ) ) {
                check( false, std::string( "batching case: the " ) + mode + " run with '" + batches[i] + "' produced no output" );
                return;
            }
            const int changes = batchPlanChanges( dir );
            check( i == 0 ? changes == 0 : changes > 0, std::string( "batching: the " ) + mode + " run with '" + batches[i] + "' " + ( i == 0 ? "did not batch" : "batched" ) +
                                                         " (logged plan re-records: " + std::to_string( changes ) + ")" );
        }
        for ( int i = 1; i < 3; ++i )
            check( maxDiff( base[0], base[i] ) == 0.0 && maxDiff( atlas[0], atlas[i] ) == 0.0 && maxDiff( reservoir[0], reservoir[i] ) == 0.0,
                   std::string( "batching: " ) + mode + " '" + batches[i] + "' equals nobatch bit for bit (base, atlas, reservoir atlas)" );
    }
}

}

/**
 * @brief Runs the zone runtime checks and returns non-zero on any failed check.
 * @return [int] 0 when every check passed or the run was skipped, 1 otherwise.
 */
int main() {
    const std::filesystem::path exe = exePath();
    const std::filesystem::path fixtures = PHOENIX_ZONE_RUNTIME_FIXTURES;
    Field expected_initial, expected_base, expected_core;
    if ( !std::filesystem::exists( exe ) ||
         !( readNpy( fixtures / "initial.npy", expected_initial ) && readNpy( fixtures / "base_final.npy", expected_base ) &&
            readNpy( fixtures / "level1_core.npy", expected_core ) ) ) {
        std::printf( "NOTICE: executable '%s' or the fixtures in '%s' not found; zone runtime checks skipped\n", exe.string().c_str(),
                     fixtures.string().c_str() );
        return 0;
    }
    const std::filesystem::path scratch = std::filesystem::temp_directory_path() / "phoenix_zone_runtime_test";
    Field initial[2], base[2], atlas[2];
    const char* modes[2] = { "fused", "sequential" };
    for ( int i = 0; i < 2; ++i )
        if ( !simulate( modes[i], scratch / modes[i], initial[i], base[i], atlas[i] ) ) {
            std::printf( "NOTICE: no output from the %s run (no device?); zone runtime checks skipped\n", modes[i] );
            return 0;
        }
    for ( int i = 0; i < 2; ++i ) {
        const std::string name = modes[i];
        check( maxDiff( initial[i], expected_initial ) == 0.0, name + ": the initial state equals the one the fixtures were made from" );
        check( maxDiff( base[i], expected_base ) < kTolerance * maxModulus( expected_base ), name + ": the base composite matches the NumPy reference" );
        check( maxDiff( coreOf( atlas[i] ), expected_core ) < kTolerance * maxModulus( expected_core ), name + ": the zone core matches the NumPy reference" );
    }
    check( maxDiff( base[0], base[1] ) == 0.0, "fused equals sequential bit for bit on the base" );
    check( maxDiff( atlas[0], atlas[1] ) == 0.0, "fused equals sequential bit for bit on the atlas" );
    testEnvelopes( scratch );
    testBatching( scratch );
    std::printf( g_failures ? "zone runtime test: %d check(s) FAILED\n" : "zone runtime test: all checks passed\n", g_failures );
    return g_failures ? 1 : 0;
}
