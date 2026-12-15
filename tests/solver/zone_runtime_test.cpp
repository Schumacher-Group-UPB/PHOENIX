/**
 * @file zone_runtime_test.cpp
 * @brief Pins the refinement-zone runtime: a periodic nlse2d base with one x2 zone, run fused and sequential, must agree bit
 * for bit and must match the NumPy reference (tests/zones/multilevel.py) for the base composite and the zone
 * core. A second case runs gpscalar with a vortex, a pump into the reservoir and a pulse with a time profile on an
 * `auto x2` zone: fused equals sequential, the reservoir exists on the level, and the base composite is closer to a uniform run at
 * the finest resolution than the base grid alone. Phase 4 cases: gptetm (four state components), a six-component system (two transfer launches per level fill),
 * nlse2d with two further schemes, overlapping and separated zones, the FFT mask filter with zones (identity mask, accuracy against the filtered uniform fine run), and the refused features
 * (adaptive stepping, noise, imaginary time, SSFM). Zone changes of a running simulation (timeline events with the key `--zone`): the same list, a move and its reverse, a parent moved with its child, a
 * rejected move, a drifting packet tracked by a moving zone, removing every zone, batched / fused equality with moves. Resume from a `.phoenix` project (`--project import`): bit-identical continuation with level cores,
 * refusal under other zones, interpolated fallback without cores.
 * @note Runs the built executable on a GPU (`PHOENIX_TEST_BACKEND`, default `cuda`); the fixtures in
 * tests/solver/zone_runtime_fixtures come from tests/zones/export_runtime_fixture.py. Skipped with a notice when the
 * executable or the fixtures are missing or the run produces no output (no device).
 */

#include <cctype>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <algorithm>
#include <string>
#include <utility>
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

/**
 * @brief A periodic 96 x 96 system run of the zone phase 4 cases.
 */
struct SystemCase {
    std::string system;                ///< Words after `--system` (a built-in name with parameters, or the path of a `.system` file in quotes).
    std::string envelopes;             ///< The `--envelope` clauses.
    std::vector<std::string> outputs;  ///< State components dumped (and expected as `level1_<name>.npy`).
};

constexpr int kSystemN = 96;       ///< Cells per axis of the base grid of runSystemCase() (node spacing 0.5).
constexpr int kSystemSteps = 20;   ///< Steps of `kSystemDt` of the phase 4 cases.
constexpr double kSystemDt = 0.02; ///< Time step of the phase 4 cases.

/**
 * @brief Runs a system case on a periodic grid and loads its outputs.
 * @param[in] c [const SystemCase&] System, envelopes and outputs.
 * @param[in] scheme [const std::string&] Scheme name as in `--solver` (e.g. `rk4`, `heun2`).
 * @param[in] mode [const std::string&] `fused` or `sequential`.
 * @param[in] zone [const std::string&] `--zone` clauses, empty for none.
 * @param[in] factor [int] Uniform refinement of the base grid: `n = 96 factor` cells, `dt / factor^2`, `factor^2` times the steps (node-aligned with the zone level cells).
 * @param[in] dir [const std::filesystem::path&] Output directory.
 * @param[out] fields [std::vector<Field>&] One field per entry of `c.outputs`; filled only on success.
 * @return [bool] false when the run produced no output for some component.
 */
bool runSystemCase( const SystemCase& c, const std::string& scheme, const std::string& mode, const std::string& zone, int factor,
                    const std::filesystem::path& dir, std::vector<Field>& fields ) {
    std::filesystem::remove_all( dir );
    std::filesystem::create_directories( dir );
    const char* backend = std::getenv( "PHOENIX_TEST_BACKEND" );
    const int n = kSystemN * factor;
    const double length = 0.5 * kSystemN / n * ( n - 1 );
    std::string outputs;
    for ( const std::string& name : c.outputs ) outputs += " --process output final " + name + " type npy";
    const std::string cmd = "\"\"" + exePath().string() + "\" -headless --cli mute --system " + c.system + " --N " + std::to_string( n ) + " " + std::to_string( n ) +
                            " --L " + std::to_string( length ) + " " + std::to_string( length ) + " --boundary periodic " + c.envelopes + " --time " +
                            std::to_string( kSystemSteps * kSystemDt ) + " step " + std::to_string( kSystemDt / ( factor * factor ) ) + " --solver " + scheme + " " + mode +
                            " --precision fp64 --backend " + ( backend ? backend : "cuda" ) + " --process output not \"*\"" + outputs + " " + zone + " --path \"" +
                            dir.string() + "\" > \"" + ( dir / "run.log" ).string() + "\" 2>&1\"";
    std::system( cmd.c_str() );
    fields.assign( c.outputs.size(), Field{} );
    for ( std::size_t i = 0; i < c.outputs.size(); ++i )
        if ( !readNpy( dir / ( c.outputs[i] + ".npy" ), fields[i] ) ) return false;
    return true;
}

/**
 * @brief Whether every value of a set of fields is finite.
 * @param[in] fields [const std::vector<Field>&] The fields.
 * @return [bool] true when no value is NaN or infinite.
 */
bool allFinite( const std::vector<Field>& fields ) {
    for ( const Field& f : fields )
        for ( const Complex& v : f.values )
            if ( !std::isfinite( v.real() ) || !std::isfinite( v.imag() ) ) return false;
    return true;
}

/**
 * @brief Largest difference between two sets of fields relative to the largest modulus of the second set.
 * @param[in] a [const std::vector<Field>&] Fields under test.
 * @param[in] b [const std::vector<Field>&] Reference fields.
 * @return [double] max over fields of `max |a - b|` divided by the largest modulus over `b`, infinity on shape mismatch.
 */
double relativeMaxDiff( const std::vector<Field>& a, const std::vector<Field>& b ) {
    double diff = 0.0, scale = 1e-300;
    for ( std::size_t i = 0; i < a.size(); ++i ) {
        diff = std::fmax( diff, maxDiff( a[i], b[i] ) );
        scale = std::fmax( scale, maxModulus( b[i] ) );
    }
    return diff / scale;
}

/**
 * @brief A rectangle of base cells, end exclusive.
 */
struct CellRect {
    int x0, y0, x1, y1; ///< Columns `x0 .. x1` and rows `y0 .. y1`.
};

/**
 * @brief Relative L2 error of a base composite set against a uniform run restricted to the base.
 * @param[in] a [const std::vector<Field>&] Base composite of every output.
 * @param[in] fine [const std::vector<Field>&] Uniform run with twice the cells per axis.
 * @param[in] cells [const std::vector<CellRect>&] Rectangles the error is measured in; empty for the whole domain.
 * @return [double] `sqrt(sum |a - restrict(fine)|^2 / sum |restrict(fine)|^2)` over all outputs and cells.
 */
double errorAgainstFine( const std::vector<Field>& a, const std::vector<Field>& fine, const std::vector<CellRect>& cells = {} ) {
    double num = 0.0, den = 0.0;
    for ( std::size_t i = 0; i < a.size(); ++i ) {
        const Field r = restrictO4( fine[i] );
        for ( int row = 0; row < r.rows; ++row )
            for ( int col = 0; col < r.cols; ++col ) {
                bool inside = cells.empty();
                for ( const CellRect& c : cells ) inside = inside || ( col >= c.x0 && col < c.x1 && row >= c.y0 && row < c.y1 );
                if ( !inside ) continue;
                const std::size_t k = std::size_t( row ) * std::size_t( r.cols ) + std::size_t( col );
                num += std::norm( a[i].values[k] - r.values[k] );
                den += std::norm( r.values[k] );
            }
    }
    return std::sqrt( num / den );
}

/**
 * @brief Whether the level-1 atlas dumps of every output exist and are finite and non-zero.
 * @param[in] c [const SystemCase&] The system case.
 * @param[in] dir [const std::filesystem::path&] Output directory of a zone run.
 * @return [bool] true when `level1_<name>.npy` exists for every output and carries a finite non-zero field.
 */
bool atlasesPresent( const SystemCase& c, const std::filesystem::path& dir ) {
    std::vector<Field> atlases( c.outputs.size() );
    for ( std::size_t i = 0; i < c.outputs.size(); ++i )
        if ( !readNpy( dir / ( "level1_" + c.outputs[i] + ".npy" ), atlases[i] ) || !( maxModulus( atlases[i] ) > 0.0 ) ) return false;
    return allFinite( atlases );
}

/**
 * @brief Runs gpscalar with a vortex initial state and an FFT mask filter on the periodic base.
 * @param[in] n [int] Cells per axis; the node spacing is `0.5 * 96 / n`, so every grid has the period of the 96-cell base.
 * @param[in] steps [int] Number of steps of `dt`.
 * @param[in] dt [double] Time step.
 * @param[in] mode [const std::string&] `fused` or `sequential`.
 * @param[in] zone [const std::string&] Zone clause text, empty for none.
 * @param[in] fft [const std::string&] The `--envelope fft_mask ...` and `--fft ...` words, empty for no filter.
 * @param[in] dir [const std::filesystem::path&] Output directory.
 * @return [bool] false when the run wrote no `psi.npy`.
 */
bool runFftCase( int n, int steps, double dt, const std::string& mode, const std::string& zone, const std::string& fft, const std::filesystem::path& dir ) {
    std::filesystem::remove_all( dir );
    std::filesystem::create_directories( dir );
    const char* backend = std::getenv( "PHOENIX_TEST_BACKEND" );
    const std::string length = std::to_string( 0.5 * 96.0 / n * ( n - 1 ) );
    const std::string gauss = "exp(-((x-0.37)^2+(y+0.21)^2)/4)";
    const std::string cmd = "\"\"" + exePath().string() + "\" -headless --cli mute --system gpscalar --N " + std::to_string( n ) + " " + std::to_string( n ) + " --L " + length + " " +
                            length + " --boundary periodic --envelope initial_state 1 add expr \"(x-0.37)*" + gauss + "\" --envelope initial_state 1 add+complex expr \"(y+0.21)*" +
                            gauss + "\" --time " + std::to_string( steps * dt ) + " step " + std::to_string( dt ) + " --solver rk4 " + mode + " --precision fp64 --backend " +
                            ( backend ? backend : "cuda" ) + " --process output not \"*\" --process output final psi type npy " + fft + " " + zone + " --path \"" + dir.string() +
                            "\" > \"" + ( dir / "run.log" ).string() + "\" 2>&1\"";
    std::system( cmd.c_str() );
    return std::filesystem::exists( dir / "psi.npy" );
}

/**
 * @brief The FFT mask filter with an x2 zone: an all-ones mask changes nothing, the narrow low pass is carried into the zone.
 * @param[in] scratch [const std::filesystem::path&] Work directory.
 * @note Identity: an all-ones mask (`every 5`) gives the base and the atlas of the run without `--fft` to round-off (`1e-12` relative to the largest modulus), fused and sequential.
 * Accuracy: a Gaussian low pass `exp(-r^2 / 100)` of the mode index (a cut well below the base Nyquist), applied once after 10 steps. The mask of the uniform run at twice the
 * resolution (192 cells, same period, `dt / 4`, cadence 40) is the same function of the mode index, so it cuts the same physical wavenumbers. The zoned base composite must be
 * at least twice as close to that run (restricted to the base) as the base grid filtered without zones, and the filter must change the zone core visibly (a zone that ignored the
 * filter would keep the unfiltered core). Fused and sequential agree bit for bit with the filter. A run without output fails the case.
 */
void testFft( const std::filesystem::path& scratch ) {
    const std::string zone = "--zone x2 cells 28 28 68 68";
    const std::string ones = "--envelope fft_mask 1 add expr \"1\" --fft every 5";
    const std::string narrow = "--envelope fft_mask 1 add expr \"exp(-(x^2+y^2)/100)\" --fft every 10 once";
    const std::string narrow_fine = "--envelope fft_mask 1 add expr \"exp(-((2*x)^2+(2*y)^2)/100)\" --fft every 40 once";
    const char* modes[2] = { "fused", "sequential" };
    Field plain[2], identity[2], filtered[2], atlas_plain, atlas_filtered;
    for ( int i = 0; i < 2; ++i ) {
        const std::string tag = std::string( "fft_" ) + modes[i];
        if ( !runFftCase( 96, 20, 0.02, modes[i], zone, "", scratch / ( tag + "_plain" ) ) || !runFftCase( 96, 20, 0.02, modes[i], zone, ones, scratch / ( tag + "_ones" ) ) ||
             !runFftCase( 96, 20, 0.02, modes[i], zone, narrow, scratch / ( tag + "_narrow" ) ) || !readNpy( scratch / ( tag + "_plain" ) / "psi.npy", plain[i] ) ||
             !readNpy( scratch / ( tag + "_ones" ) / "psi.npy", identity[i] ) || !readNpy( scratch / ( tag + "_narrow" ) / "psi.npy", filtered[i] ) ) {
            check( false, std::string( "fft case: the " ) + modes[i] + " runs produced no output" );
            return;
        }
        Field atlas_ones;
        const bool read = readNpy( scratch / ( tag + "_plain" ) / "level1_psi.npy", atlas_plain ) && readNpy( scratch / ( tag + "_ones" ) / "level1_psi.npy", atlas_ones ) &&
                          readNpy( scratch / ( tag + "_narrow" ) / "level1_psi.npy", atlas_filtered );
        check( read, std::string( "fft case: " ) + modes[i] + " atlases written" );
        if ( !read ) return;
        check( maxDiff( plain[i], identity[i] ) < kTolerance * maxModulus( plain[i] ) && maxDiff( atlas_plain, atlas_ones ) < kTolerance * maxModulus( atlas_plain ),
               std::string( "fft: an all-ones mask leaves the " ) + modes[i] + " zoned run unchanged to round-off" );
    }
    check( maxDiff( filtered[0], filtered[1] ) == 0.0, "fft: fused equals sequential bit for bit on the filtered base" );

    Field fine, base_only;
    if ( !runFftCase( 192, 80, 0.005, "fused", "", narrow_fine, scratch / "fft_fine" ) || !readNpy( scratch / "fft_fine" / "psi.npy", fine ) ||
         !runFftCase( 96, 20, 0.02, "fused", "", narrow, scratch / "fft_base" ) || !readNpy( scratch / "fft_base" / "psi.npy", base_only ) ) {
        check( false, "fft case: the uniform runs produced no output" );
        return;
    }
    const Field reference = restrictO4( fine );
    const double error_base = relativeL2( base_only, reference ), error_zoned = relativeL2( filtered[0], reference );
    std::printf( "fft case: base error against the filtered uniform fine run: no zones %.3e, zones %.3e\n", error_base, error_zoned );
    check( error_zoned < 0.5 * error_base, "fft: the filtered zoned base is at least twice as close to the filtered uniform fine run as the filtered base grid alone" );
    check( maxDiff( atlas_plain, atlas_filtered ) > 1e-3 * maxModulus( atlas_plain ), "fft: the filter changes the zone core" );
}

/**
 * @brief Refused combinations: a run with zones and a feature the zones do not support must stop with an error naming `--zone`.
 * @param[in] scratch [const std::filesystem::path&] Work directory.
 * @note Adaptive stepping, stochastic noise, imaginary time, the SSFM scheme and an explicit subgrid layout, each on a gpscalar run with one x2 zone: the run writes no output and its
 * log names the feature.
 */
void testRefusals( const std::filesystem::path& scratch ) {
    struct Refusal {
        const char* name;       ///< Case name.
        const char* system;     ///< Words after `--system`.
        const char* extra;      ///< Words appended to the command line.
        const char* expected;   ///< Text the log must contain.
    };
    const Refusal cases[] = { { "adaptive", "gpscalar", "--solver dp45 adaptive", "adaptive time stepping" },
                              { "noise", "gpscalar stochastic_amplitude 0.1", "", "stochastic noise" },
                              { "imaginary time", "gpscalar", "--imagTime 1.0", "imaginary time" },
                              { "ssfm", "gpscalar", "--solver ssfm", "SSFM" },
                              { "subgrids", "gpscalar", "--solver rk4 subgrid 2 2", "drop the explicit subgrid layout" } };
    const char* backend = std::getenv( "PHOENIX_TEST_BACKEND" );
    for ( const Refusal& c : cases ) {
        const std::filesystem::path dir = scratch / ( std::string( "refuse_" ) + c.name );
        std::filesystem::remove_all( dir );
        std::filesystem::create_directories( dir );
        const std::string cmd = "\"\"" + exePath().string() + "\" -headless --cli mute --system " + c.system +
                                " --N 96 96 --L 47.5 47.5 --boundary periodic --envelope initial_state 1 add width 4 4 pos 0 0 --time 0.1 step 0.02 --backend " +
                                ( backend ? backend : "cuda" ) + " --process output not \"*\" --process output final psi type npy " + c.extra +
                                " --zone x2 cells 28 28 68 68 --path \"" + dir.string() + "\" > \"" + ( dir / "run.log" ).string() + "\" 2>&1\"";
        std::system( cmd.c_str() );
        std::ifstream in( dir / "run.log" );
        const std::string log( ( std::istreambuf_iterator<char>( in ) ), std::istreambuf_iterator<char>() );
        check( !std::filesystem::exists( dir / "psi.npy" ) && log.find( "--zone" ) != std::string::npos && log.find( c.expected ) != std::string::npos,
               std::string( "refusal: zones with " ) + c.name + " stop with an error that names the feature" );
    }
}

/**
 * @brief The systems and schemes of refinement phase 4.
 * @param[in] scratch [const std::filesystem::path&] Work directory.
 * @note Per case an x2 zone: fused equals sequential within the fused tolerance, every component has a finite atlas, and the zoned base is at least twice as
 * close to the uniform run at twice the resolution as the base grid alone. Cases: gptetm (four state components with reservoirs, pumps, potential and pulse),
 * a six-component system (fixtures/multicomp.system: every level transfer takes two launches), and nlse2d with `heun2` (two stages) and `dp45` (seven stages, wide ring).
 * Then overlapping zones against the equivalent single zone (errors within 25 percent) and two separated zones around two features in both list orders (base bit-identical,
 * error inside the cores at least halved).
 * A run without output fails the case.
 */
void testSystems( const std::filesystem::path& scratch ) {
    const std::string gauss = "exp(-((x-0.37)^2+(y+0.21)^2)/4)";
    const std::string vortex = "\"(x-0.37)*" + gauss + "\"";
    const std::string vortex_imag = "\"(y+0.21)*" + gauss + "\"";
    const auto vortexAt = [&]( const std::string& slot, const std::string& amp ) {
        return " --envelope " + slot + " " + amp + " add expr " + vortex + " --envelope " + slot + " " + amp + " add+complex expr " + vortex_imag;
    };
    const SystemCase tetm{ "gptetm",
                           vortexAt( "initial_state_plus", "10" ) + " --envelope initial_state_minus 6 add width 4 4 pos 0.5 -0.3 --envelope pump_plus 3 add width 3 3 pos 0.4 -0.2" +
                               " --envelope pump_minus 2 add width 3 3 pos -0.4 0.2 --envelope potential_plus 2e-4 add width 4 4 pos -1 0.5" +
                               " --envelope pulse_minus 1e-3 add+complex width 3 3 pos 0.5 0 charge 1 time gauss 0.2 0.1 0",
                           { "psi_plus", "psi_minus", "n_plus", "n_minus" } };
    const SystemCase six{ "\"" + ( std::filesystem::path( PHOENIX_ZONE_RUNTIME_FIXTURES ) / "multicomp.system" ).string() + "\"",
                          vortexAt( "initial_state_a", "1" ) + " --envelope initial_state_b 0.6 add width 4 4 pos 0.5 -0.3 --envelope initial_state_c 0.4 add width 5 5 pos -1 1" +
                              " --envelope pump 3 add width 3 3 pos 0.4 -0.2",
                          { "psi_a", "psi_b", "psi_c", "n_a", "n_b", "n_c" } };
    const SystemCase nlse{ "nlse2d g 1", vortexAt( "initial_state", "1" ), { "psi" } };
    const std::string x2 = "--zone x2 cells 28 28 68 68";

    struct Entry {
        const char* name;
        const SystemCase* system;
        const char* scheme;
        bool accuracy;
    };
    const Entry entries[] = { { "gptetm", &tetm, "rk4", true }, { "multicomp", &six, "rk4", true }, { "nlse2d heun2", &nlse, "heun2", true }, { "nlse2d dp45", &nlse, "dp45", true } };
    std::vector<Field> fine_nlse;
    for ( const Entry& e : entries ) {
        const std::string tag = std::string( e.name );
        const std::filesystem::path dir = scratch / ( "sys_" + std::string( e.system->outputs.front() ) + "_" + e.scheme );
        std::vector<Field> fused, sequential, coarse, fine;
        if ( !runSystemCase( *e.system, e.scheme, "fused", x2, 1, dir / "fused", fused ) || !runSystemCase( *e.system, e.scheme, "sequential", x2, 1, dir / "sequential", sequential ) ||
             !runSystemCase( *e.system, e.scheme, "fused", "", 1, dir / "coarse", coarse ) || !runSystemCase( *e.system, e.scheme, "fused", "", 2, dir / "fine", fine ) ) {
            check( false, tag + ": a run produced no output" );
            continue;
        }
        const double fused_diff = relativeMaxDiff( fused, sequential );
        check( fused_diff < 1e-12, tag + ": fused equals sequential within 1e-12 (got " + std::to_string( fused_diff ) + ")" );
        check( allFinite( fused ), tag + ": the zoned base is finite" );
        check( atlasesPresent( *e.system, dir / "fused" ), tag + ": every state component has a finite non-zero level-1 atlas" );
        const double error_coarse = errorAgainstFine( coarse, fine ), error_zoned = errorAgainstFine( fused, fine );
        std::printf( "%s: base error against the uniform fine run: no zones %.3e, zones %.3e, fused/sequential %.1e\n", e.name, error_coarse, error_zoned, fused_diff );
        check( error_zoned < 0.5 * error_coarse, tag + ": the zoned base is at least twice as close to the uniform fine run as the base grid alone" );
        if ( e.system == &nlse && std::string( e.scheme ) == "heun2" ) fine_nlse = fine;
    }

    if ( fine_nlse.empty() ) return;
    const SystemCase nlse_far{ "nlse2d g 1", vortexAt( "initial_state", "1" ) + " --envelope initial_state 0.5 add width 3 3 pos -10 8 --envelope initial_state 0.5 add width 3 3 pos 10 -8",
                               { "psi" } };
    std::vector<Field> single, overlap, coarse_far, fine_far, far_a, far_b;
    const std::filesystem::path dir = scratch / "geometry";
    const std::string far_a_zones = "--zone x2 cells 18 54 38 74 --zone x2 cells 58 22 78 42";
    const std::string far_b_zones = "--zone x2 cells 58 22 78 42 --zone x2 cells 18 54 38 74";
    if ( !runSystemCase( nlse, "heun2", "fused", "--zone x2 cells 20 28 76 68", 1, dir / "single", single ) ||
         !runSystemCase( nlse, "heun2", "fused", "--zone x2 cells 20 28 52 68 --zone x2 cells 44 28 76 68", 1, dir / "overlap", overlap ) ||
         !runSystemCase( nlse_far, "heun2", "fused", "", 1, dir / "coarse_far", coarse_far ) || !runSystemCase( nlse_far, "heun2", "fused", "", 2, dir / "fine_far", fine_far ) ||
         !runSystemCase( nlse_far, "heun2", "fused", far_a_zones, 1, dir / "far_a", far_a ) || !runSystemCase( nlse_far, "heun2", "fused", far_b_zones, 1, dir / "far_b", far_b ) ) {
        check( false, "geometry: a run produced no output" );
        return;
    }
    const double error_single = errorAgainstFine( single, fine_nlse ), error_overlap = errorAgainstFine( overlap, fine_nlse );
    std::printf( "geometry: error against the uniform fine run: single zone %.3e, overlapping zones %.3e\n", error_single, error_overlap );
    check( std::fabs( error_overlap - error_single ) < 0.25 * error_single, "geometry: two overlapping zones are as accurate as the equivalent single zone" );
    const std::vector<CellRect> cores = { { 18, 54, 38, 74 }, { 58, 22, 78, 42 } };
    const double core_coarse = errorAgainstFine( coarse_far, fine_far, cores ), core_zoned = errorAgainstFine( far_a, fine_far, cores );
    std::printf( "geometry: error inside the two separated cores: no zones %.3e, zones %.3e\n", core_coarse, core_zoned );
    check( core_zoned < 0.6 * core_coarse, "geometry: the separated zones improve the base inside their cores" );
    check( maxDiff( far_a[0], far_b[0] ) == 0.0, "geometry: two separated zones give the same base in either list order (atlas position is irrelevant)" );
}

/**
 * @brief Initial state of the levels: an envelope-fed component starts from the envelope evaluated on the level's own cells.
 * @param[in] scratch [const std::filesystem::path&] Work directory.
 * @note nlse2d with a formula initial state and one x2 zone, run for a single step of 1e-13 (the solver needs one step): the dumped level-1 core must equal the formula at the level cell positions to within 1e-10 (the step changes it by about 1e-12; the bicubic interpolation error of the base state is about 1e-3).
 * Then gpscalar with the `9cell4th` stencil, where the base error sits at the floor the interpolated initial state used to impose: the zoned base must be
 * closer to the uniform fine run than the base grid alone. A run without output fails the case.
 */
void testInitialState( const std::filesystem::path& scratch ) {
    const std::filesystem::path dir = scratch / "init_state";
    std::filesystem::remove_all( dir );
    std::filesystem::create_directories( dir );
    const char* backend = std::getenv( "PHOENIX_TEST_BACKEND" );
    const std::string cmd = "\"\"" + exePath().string() + "\" -headless --cli mute --system nlse2d g 1 --N 40 40 --L 19.5 19.5 --boundary periodic" +
                            " --envelope initial_state 1 add expr \"exp(-((x-0.37)^2+(y+0.21)^2)/4)\" --time 1e-13 step 1e-13 --solver rk4 fused --precision fp64 --backend " +
                            ( backend ? backend : "cuda" ) + " --process output not \"*\" --process output final psi type npy --zone x2 cells 10 10 28 28 --path \"" +
                            dir.string() + "\" > \"" + ( dir / "run.log" ).string() + "\" 2>&1\"";
    std::system( cmd.c_str() );
    Field atlas;
    int gx0 = 0, gy0 = 0;
    {
        std::ifstream blocks( dir / "level1_blocks.txt" );
        std::string line;
        while ( std::getline( blocks, line ) )
            if ( !line.empty() && std::isdigit( static_cast<unsigned char>( line[0] ) ) ) {
                int zone, ox, oy, w, h;
                std::sscanf( line.c_str(), "%d %d %d %d %d %d %d", &zone, &ox, &oy, &w, &h, &gx0, &gy0 );
            }
    }
    if ( !readNpy( dir / "level1_psi.npy", atlas ) ) {
        check( false, "initial state: the zero-time run produced no level atlas" );
        return;
    }
    const double dx = 0.5, half = 0.5 * 19.5;
    const auto envelope = [&]( int column, int row ) {
        const double x = -half - 0.5 * dx + ( gx0 - kRing + column + 0.5 ) * 0.5 * dx, y = -half - 0.5 * dx + ( gy0 - kRing + row + 0.5 ) * 0.5 * dx;
        return std::exp( -( ( x - 0.37 ) * ( x - 0.37 ) + ( y + 0.21 ) * ( y + 0.21 ) ) / 4.0 );
    };
    const int block = 2 * kZoneCells + 2 * kRing;
    double worst = 0.0;
    for ( int row = 0; row < atlas.rows; ++row )
        for ( int column = 0; column < atlas.cols; ++column ) {
            const bool core = column >= kRing && column < kRing + 2 * kZoneCells && row >= kRing && row < kRing + 2 * kZoneCells;
            const bool padding = column >= block || row >= block;
            if ( !core && !padding ) continue;
            worst = std::fmax( worst, std::abs( atlas.values[std::size_t( row ) * std::size_t( atlas.cols ) + std::size_t( column )] - ( core ? envelope( column, row ) : 0.0 ) ) );
        }
    std::printf( "initial state: largest core deviation from the envelope at the level cell positions %.2e\n", worst );
    check( worst < 1e-10, "initial state: every level core cell equals the envelope at its own position and the unused padding is zero" );

    const std::string gauss = "exp(-((x-0.37)^2+(y+0.21)^2)/4)";
    const SystemCase gps{ "gpscalar",
                          " --envelope initial_state 1 add expr \"(x-0.37)*" + gauss + "\" --envelope initial_state 1 add+complex expr \"(y+0.21)*" + gauss + "\"",
                          { "psi" } };
    const std::string scheme = "rk4 hamilton 9cell4th";
    std::vector<Field> zoned, coarse, fine;
    if ( !runSystemCase( gps, scheme, "fused", "--zone x2 cells 28 28 68 68", 1, scratch / "init_9cell4th" / "zoned", zoned ) ||
         !runSystemCase( gps, scheme, "fused", "", 1, scratch / "init_9cell4th" / "coarse", coarse ) ||
         !runSystemCase( gps, scheme, "fused", "", 2, scratch / "init_9cell4th" / "fine", fine ) ) {
        check( false, "initial state: a 9cell4th run produced no output" );
        return;
    }
    const double error_coarse = errorAgainstFine( coarse, fine ), error_zoned = errorAgainstFine( zoned, fine );
    std::printf( "9cell4th gpscalar: base error against the uniform fine run: no zones %.3e, zones %.3e\n", error_coarse, error_zoned );
    check( error_zoned < error_coarse, "initial state: with the 9cell4th stencil the zoned base is closer to the uniform fine run than the base grid alone" );
}

/**
 * @brief One run of the zone change cases: a travelling nlse2d wave packet, optional zones and a timeline of zone changes.
 */
struct ChangeRun {
    std::vector<std::string> zones;                          ///< Initial zones: the words after `--zone`, one entry per clause.
    std::vector<std::pair<int, std::string>> changes;        ///< Zone changes: (step after which the change is applied, zone lines of the new list separated by `\n`).
    std::string mode = "fused";                              ///< `fused` or `sequential`.
    std::string batch;                                       ///< Words after the mode in `--solver` (`nobatch`, `batch 4`), empty for the default.
    std::string boundary = "periodic";                       ///< Boundary condition; a periodic axis disables plan batching.
    int steps = 100;                                         ///< Steps of `kChangeDt / factor^2` (the run ends after exactly this many).
    int factor = 1;                                          ///< Uniform refinement: `96 factor` cells per axis, `factor^2` times the steps.
    std::string initial_load;                                ///< Path of a matrix that replaces the packet as initial state (the packet clause is dropped).
    std::string dump_at;                                     ///< Time in ps of an extra base dump `psi_at_<t>.npy`, empty for none.
};

constexpr int kChangeN = 96;         ///< Base cells per axis of the zone change cases (node spacing 0.5).
constexpr double kChangeDt = 0.02;   ///< Base time step of the zone change cases.

/**
 * @brief Text of an x2 zone clause body.
 * @param[in] level [int] Refinement level.
 * @param[in] x0 [int] First column.
 * @param[in] y0 [int] First row.
 * @param[in] x1 [int] End column.
 * @param[in] y1 [int] End row.
 * @return [std::string] `x<2^l> cells x0 y0 x1 y1`.
 */
std::string zoneText( int level, int x0, int y0, int x1, int y1 ) {
    return "x" + std::to_string( 1 << level ) + " cells " + std::to_string( x0 ) + " " + std::to_string( y0 ) + " " + std::to_string( x1 ) + " " + std::to_string( y1 );
}

/**
 * @brief Formats a number with enough digits for a command line.
 * @param[in] v [double] Value.
 * @return [std::string] The value in `%.12g`.
 */
std::string number( double v ) {
    char buf[40];
    std::snprintf( buf, sizeof buf, "%.12g", v );
    return buf;
}

/**
 * @brief Runs one zone change case and loads the base dumps.
 * @param[in] spec [const ChangeRun&] The run.
 * @param[in] dir [const std::filesystem::path&] Output directory; the debug log is `run.log`, the timeline `changes.json`.
 * @return [bool] false when the run wrote no final `psi.npy`.
 * @note The run ends after `steps` steps (the end time lies half a step before the last one). A change at step `m` is a timeline event half a step before
 * step `m`, which the session applies right after step `m` and which ends a plan batch there.
 */
bool runChangeCase( const ChangeRun& spec, const std::filesystem::path& dir ) {
    std::filesystem::remove_all( dir );
    std::filesystem::create_directories( dir );
    const char* backend = std::getenv( "PHOENIX_TEST_BACKEND" );
    const int n = kChangeN * spec.factor;
    const double dt = kChangeDt / ( spec.factor * spec.factor );
    const int steps = spec.steps * spec.factor * spec.factor;
    const std::string length = number( 0.5 * kChangeN / n * ( n - 1 ) );
    std::string timeline;
    if ( !spec.changes.empty() ) {
        std::string events;
        for ( const auto& [step, lines] : spec.changes ) {
            std::string escaped;
            for ( char ch : lines ) escaped += ch == '\n' ? std::string( "\\n" ) : std::string( 1, ch );
            events += std::string( events.empty() ? "" : "," ) + "{\"t\":" + number( ( step - 0.5 ) * dt ) + ",\"key\":\"--zone\",\"value\":\"" + escaped + "\",\"category\":\"parameter\"}";
        }
        std::ofstream( dir / "changes.json" ) << "{\"events\":[" << events << "]}";
        timeline = " --timeline \"" + ( dir / "changes.json" ).string() + "\"";
    }
    std::string zones;
    for ( const std::string& z : spec.zones ) zones += " --zone " + z;
    const std::string initial = spec.initial_load.empty() ? " --envelope initial_state 1 add width 3 3 pos -8 -3 momenta 1.5 0.5"
                                                          : " --envelope initial_state load \"" + spec.initial_load + "\" 1 add";
    const std::string cmd = "\"\"" + exePath().string() + "\" -headless --cli mute loglevel debug --system nlse2d g 1 --N " + std::to_string( n ) + " " + std::to_string( n ) + " --L " +
                            length + " " + length + " --boundary " + spec.boundary + initial + " --time " + number( ( steps - 0.5 ) * dt ) + " step " + number( dt ) + " --solver rk4 " +
                            spec.mode + " " + spec.batch + " --precision fp64 --backend " + ( backend ? backend : "cuda" ) +
                            " --process output not \"*\" --process output initial psi type npy --process output final psi type npy" +
                            ( spec.dump_at.empty() ? std::string() : " --process output psi at " + spec.dump_at + " type npy" ) + zones + timeline + " --path \"" + dir.string() +
                            "\" > \"" + ( dir / "run.log" ).string() + "\" 2>&1\"";
    std::system( cmd.c_str() );
    return std::filesystem::exists( dir / "psi.npy" );
}

/**
 * @brief Whether a run's log contains a text.
 * @param[in] dir [const std::filesystem::path&] Output directory of the run.
 * @param[in] needle [const std::string&] Text to find in `run.log`.
 * @return [bool] true when found.
 */
bool logHas( const std::filesystem::path& dir, const std::string& needle ) {
    std::ifstream in( dir / "run.log" );
    const std::string log( ( std::istreambuf_iterator<char>( in ) ), std::istreambuf_iterator<char>() );
    return log.find( needle ) != std::string::npos;
}

/**
 * @brief Centre of the density `|psi|^2` of a field, in cells.
 * @param[in] f [const Field&] The field.
 * @param[out] cx [double&] Centre column.
 * @param[out] cy [double&] Centre row.
 */
void centroid( const Field& f, double& cx, double& cy ) {
    double sum = 0.0, sx = 0.0, sy = 0.0;
    for ( int r = 0; r < f.rows; ++r )
        for ( int c = 0; c < f.cols; ++c ) {
            const double d = std::norm( f.values[std::size_t( r ) * std::size_t( f.cols ) + std::size_t( c )] );
            sum += d;
            sx += d * c;
            sy += d * r;
        }
    cx = sx / sum;
    cy = sy / sum;
}

/**
 * @brief Loads the base and level 1 dumps of a finished zone change run.
 * @param[in] dir [const std::filesystem::path&] Output directory.
 * @param[out] base [Field&] Final base state.
 * @param[out] atlas [Field&] Final level 1 atlas, left empty when the run ended without zones.
 * @return [bool] false when the base dump is unreadable.
 */
bool loadChange( const std::filesystem::path& dir, Field& base, Field& atlas ) {
    atlas = Field{};
    if ( std::filesystem::exists( dir / "level1_psi.npy" ) && !readNpy( dir / "level1_psi.npy", atlas ) ) return false;
    return readNpy( dir / "psi.npy", base );
}

/**
 * @brief Zone changes of a running simulation: a change to the same list, a move and its reverse, a move with a child zone, a rejected move,
 * tracking a drifting packet, removing every zone, and fused / batched equality with changes.
 * @param[in] scratch [const std::filesystem::path&] Work directory.
 * @note The changes are timeline events (`--timeline`, key `--zone`), which the session hands to Solver::setZones(). Every number the case measures is printed.
 */
void testZoneChange( const std::filesystem::path& scratch ) {
    const std::string big = zoneText( 1, 30, 30, 66, 66 ), big_moved = zoneText( 1, 33, 28, 69, 64 );
    const std::filesystem::path root = scratch / "change";

    for ( const char* mode : { "fused", "sequential" } ) {
        const std::string tag = mode;
        ChangeRun plain{ { big } };
        plain.mode = mode;
        ChangeRun same = plain;
        same.changes = { { 40, big } };
        Field base[2], atlas[2];
        if ( !runChangeCase( plain, root / ( "same_plain_" + tag ) ) || !runChangeCase( same, root / ( "same_event_" + tag ) ) ||
             !loadChange( root / ( "same_plain_" + tag ), base[0], atlas[0] ) || !loadChange( root / ( "same_event_" + tag ), base[1], atlas[1] ) ) {
            check( false, "zone change: the same-list runs produced no output (" + tag + ")" );
            continue;
        }
        check( maxDiff( base[0], base[1] ) == 0.0 && maxDiff( atlas[0], atlas[1] ) == 0.0 && base[0].rows > 0,
               "zone change: setting the same zone list mid-run continues bit for bit (" + tag + ", base and atlas)" );
        check( !logHas( root / ( "same_event_" + tag ), "Refinement zones changed" ), "zone change: the same list is not rebuilt (" + tag + ")" );
    }

    {
        ChangeRun plain{ { big } }, moved = plain, nozone;
        moved.changes = { { 40, big_moved }, { 41, big } };
        Field base[3], atlas[3];
        if ( !runChangeCase( plain, root / "move_plain" ) || !runChangeCase( moved, root / "move_back" ) || !runChangeCase( nozone, root / "move_none" ) ||
             !loadChange( root / "move_plain", base[0], atlas[0] ) || !loadChange( root / "move_back", base[1], atlas[1] ) || !loadChange( root / "move_none", base[2], atlas[2] ) ) {
            check( false, "zone change: the move and move-back runs produced no output" );
        } else {
            const double move_error = relativeL2( base[1], base[0] ), zone_effect = relativeL2( base[2], base[0] );
            std::printf( "zone change: move by (3, -2) and back one step later: base difference to the unmoved run %.3e (the zone itself changes the base by %.3e)\n", move_error, zone_effect );
            check( logHas( root / "move_back", "Refinement zones changed" ) && !logHas( root / "move_back", "rejected" ), "zone change: the move and its reverse were applied" );
            check( move_error < 0.05 * zone_effect, "zone change: moving a zone and back changes the base by less than 5 percent of what the zone does" );
            check( maxDiff( atlas[0], atlas[1] ) > 0.0 && atlas[1].rows == atlas[0].rows, "zone change: the atlas of the moved-back zone has the original layout" );
        }
    }

    {
        const std::string parent = zoneText( 1, 24, 24, 72, 72 ), child = zoneText( 2, 36, 36, 60, 60 );
        ChangeRun plain{ { parent, child } }, family = plain, rejected = plain;
        family.changes = { { 30, zoneText( 1, 27, 22, 75, 70 ) + "\n" + zoneText( 2, 39, 34, 63, 58 ) } };
        rejected.changes = { { 30, parent + "\n" + zoneText( 2, 60, 36, 84, 60 ) } };
        Field base[3], atlas[3];
        if ( !runChangeCase( plain, root / "family_plain" ) || !runChangeCase( family, root / "family_moved" ) || !runChangeCase( rejected, root / "family_rejected" ) ||
             !loadChange( root / "family_plain", base[0], atlas[0] ) || !loadChange( root / "family_moved", base[1], atlas[1] ) || !loadChange( root / "family_rejected", base[2], atlas[2] ) ) {
            check( false, "zone change: the child zone runs produced no output" );
        } else {
            std::printf( "zone change: parent and child moved together: base difference to the unmoved run %.3e\n", relativeL2( base[1], base[0] ) );
            check( logHas( root / "family_moved", "Refinement zones changed" ) && !logHas( root / "family_moved", "rejected" ), "zone change: a parent moved together with its child is applied" );
            check( relativeL2( base[1], base[0] ) < 0.05, "zone change: the moved parent and child keep the state (base within 5 percent of the unmoved run)" );
            check( logHas( root / "family_rejected", "zone change rejected" ), "zone change: moving the child out of its parent is rejected with an error" );
            check( maxDiff( base[0], base[2] ) == 0.0 && maxDiff( atlas[0], atlas[2] ) == 0.0, "zone change: a rejected change leaves the run bit-identical to one without it" );
        }
    }

    {
        const int steps = 150, every = 5;
        const std::string tag = "track";
        ChangeRun coarse;
        coarse.steps = steps;
        ChangeRun fine = coarse;
        fine.factor = 2;
        Field base_coarse, base_fine, initial, ignore, atlas;
        if ( !runChangeCase( coarse, root / ( tag + "_coarse" ) ) || !runChangeCase( fine, root / ( tag + "_fine" ) ) ||
             !loadChange( root / ( tag + "_coarse" ), base_coarse, atlas ) || !loadChange( root / ( tag + "_fine" ), base_fine, atlas ) ||
             !readNpy( root / ( tag + "_coarse" ) / "initial_psi.npy", initial ) ) {
            check( false, "zone change: the tracking reference runs produced no output" );
        } else {
            double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
            centroid( initial, x0, y0 );
            centroid( base_coarse, x1, y1 );
            const double vx = ( x1 - x0 ) / steps, vy = ( y1 - y0 ) / steps;
            const int half = 18;
            const auto around = [&]( int step ) {
                const int cx = int( std::lround( x0 + vx * step ) ), cy = int( std::lround( y0 + vy * step ) );
                return zoneText( 1, cx - half, cy - half, cx + half, cy + half );
            };
            ChangeRun tracked;
            tracked.steps = steps;
            tracked.zones = { around( 0 ) };
            for ( int m = every; m < steps; m += every ) tracked.changes.push_back( { m, around( m ) } );
            const int sx0 = int( std::lround( std::min( x0, x1 ) ) ) - half, sx1 = int( std::lround( std::max( x0, x1 ) ) ) + half;
            const int sy0 = int( std::lround( std::min( y0, y1 ) ) ) - half, sy1 = int( std::lround( std::max( y0, y1 ) ) ) + half;
            ChangeRun fixed;
            fixed.steps = steps;
            fixed.zones = { zoneText( 1, sx0, sy0, sx1, sy1 ) };
            Field base_tracked, base_fixed;
            if ( !runChangeCase( tracked, root / ( tag + "_tracked" ) ) || !runChangeCase( fixed, root / ( tag + "_fixed" ) ) ||
                 !loadChange( root / ( tag + "_tracked" ), base_tracked, ignore ) || !loadChange( root / ( tag + "_fixed" ), base_fixed, ignore ) ) {
                check( false, "zone change: the tracking runs produced no output" );
            } else {
                const Field reference = restrictO4( base_fine );
                const double e_coarse = relativeL2( base_coarse, reference ), e_tracked = relativeL2( base_tracked, reference ), e_fixed = relativeL2( base_fixed, reference );
                std::printf( "zone change: packet drifting %.2f x %.2f cells in %d steps, 36 x 36 zone moved every %d steps (%d moves): base error against the uniform fine run: base grid %.3e, "
                             "moving zone %.3e, static zone %d x %d cells %.3e\n",
                             x1 - x0, y1 - y0, steps, every, steps / every - 1, e_coarse, e_tracked, sx1 - sx0, sy1 - sy0, e_fixed );
                check( logHas( root / ( tag + "_tracked" ), "Refinement zones changed" ) && !logHas( root / ( tag + "_tracked" ), "rejected" ), "zone change: every move of the tracking zone was applied" );
                check( e_tracked < 0.5 * e_coarse, "zone change: the moving small zone keeps the packet at least twice as accurate as the base grid" );
                check( e_tracked < 10.0 * e_fixed, "zone change: the moving small zone is within a factor of ten of a static zone that covers the whole path" );
                ChangeRun every_step = tracked;
                every_step.changes.clear();
                for ( int m = 1; m < steps; ++m ) every_step.changes.push_back( { m, around( m ) } );
                Field base_every;
                if ( !runChangeCase( every_step, root / ( tag + "_every_step" ) ) || !loadChange( root / ( tag + "_every_step" ), base_every, ignore ) ) {
                    check( false, "zone change: the move-every-step run produced no output" );
                } else {
                    const double e_every = relativeL2( base_every, reference );
                    std::printf( "zone change: the same zone moved after every step (%d changes, equal lists are no-ops): base error %.3e\n", steps - 1, e_every );
                    check( !logHas( root / ( tag + "_every_step" ), "rejected" ) && e_every < 0.5 * e_coarse, "zone change: moving the zone after every step is applied and keeps the packet at least twice as accurate as the base grid" );
                }
            }
        }
    }

    {
        const int steps = 100, removal = 40;
        ChangeRun zoned{ { big } };
        zoned.steps = steps;
        zoned.dump_at = number( removal * kChangeDt );
        ChangeRun removed = zoned;
        removed.dump_at.clear();
        removed.changes = { { removal, "" } };
        Field base_zoned, base_removed, atlas;
        if ( !runChangeCase( zoned, root / "remove_zoned" ) || !runChangeCase( removed, root / "remove_removed" ) || !loadChange( root / "remove_zoned", base_zoned, atlas ) ||
             !loadChange( root / "remove_removed", base_removed, atlas ) ) {
            check( false, "zone change: the removal runs produced no output" );
        } else {
            std::filesystem::path dumped;
            for ( const auto& entry : std::filesystem::directory_iterator( root / "remove_zoned" ) ) {
                const std::string name = entry.path().filename().string();
                if ( name.rfind( "psi_at_", 0 ) == 0 && entry.path().extension() == ".npy" ) dumped = entry.path();
            }
            ChangeRun restart;
            restart.steps = steps - removal;
            restart.initial_load = dumped.generic_string();
            Field base_restart;
            if ( dumped.empty() || !runChangeCase( restart, root / "remove_restart" ) || !loadChange( root / "remove_restart", base_restart, atlas ) ) {
                check( false, "zone change: no dump at the removal time or the restart produced no output" );
            } else {
                const double difference = maxDiff( base_removed, base_restart ), effect = maxDiff( base_zoned, base_restart );
                std::printf( "zone change: zones removed after step %d: largest difference of the final base to a zone-free run from the dumped base state %.3e (zone effect %.3e)\n", removal,
                             difference, effect );
                check( logHas( root / "remove_removed", "Refinement zones removed" ), "zone change: the zones were removed" );
                check( !std::filesystem::exists( root / "remove_removed" / "level1_psi.npy" ), "zone change: no level atlas is written after the removal" );
                check( difference == 0.0, "zone change: after removing every zone the run equals a zone-free run from the dumped base state bit for bit" );
            }
        }
    }

    {
        const std::string first = zoneText( 1, 24, 26, 64, 66 ), second = zoneText( 1, 28, 24, 68, 64 ), third = zoneText( 1, 31, 23, 71, 63 );
        const std::string child = zoneText( 2, 36, 38, 52, 54 ), child_moved = zoneText( 2, 40, 36, 56, 52 );
        const std::vector<std::pair<int, std::string>> moves = { { 5, second + "\n" + child_moved }, { 6, first + "\n" + child }, { 11, third + "\n" + child_moved } };
        Field base[6], atlas[6];
        int index = 0;
        for ( const char* mode : { "fused", "sequential" } )
            for ( const char* batch : { "nobatch", "batch 4", "" } ) {
                ChangeRun run{ { first, child }, moves, mode, batch };
                run.boundary = "zero";
                run.steps = 20;
                const std::filesystem::path dir = root / ( std::string( "mix_" ) + mode + "_" + std::to_string( index ) );
                if ( !runChangeCase( run, dir ) || !loadChange( dir, base[index], atlas[index] ) ) {
                    check( false, std::string( "zone change: the " ) + mode + " run with '" + batch + "' and moves produced no output" );
                    return;
                }
                ++index;
            }
        check( maxDiff( base[0], base[1] ) == 0.0 && maxDiff( atlas[0], atlas[1] ) == 0.0 && maxDiff( base[0], base[2] ) == 0.0 && maxDiff( atlas[0], atlas[2] ) == 0.0,
               "zone change: batched equals unbatched bit for bit with moves (fused; batch 4 and the default)" );
        check( maxDiff( base[3], base[4] ) == 0.0 && maxDiff( atlas[3], atlas[4] ) == 0.0 && maxDiff( base[3], base[5] ) == 0.0 && maxDiff( atlas[3], atlas[5] ) == 0.0,
               "zone change: batched equals unbatched bit for bit with moves (sequential)" );
        check( maxDiff( base[0], base[3] ) == 0.0 && maxDiff( atlas[0], atlas[3] ) == 0.0, "zone change: fused equals sequential bit for bit with moves" );
        check( batchPlanChanges( root / "mix_fused_1" ) > 0 && batchPlanChanges( root / "mix_fused_0" ) == 0, "zone change: the batch 4 run batched across the moves and nobatch did not" );
    }
}


/**
 * @brief Runs the zone-resume base command: the travelling nlse2d packet of the change cases on one x2 zone, writing the final base, the level atlas and the patch file.
 * @param[in] dir [const std::filesystem::path&] Output directory (created, emptied first); the log is `run.log`.
 * @param[in] words [const std::string&] Words appended to the command (`--time ... step ...`, `--project ...`, extra `--zone` clauses).
 * @param[in] with_zone [bool] false drops the `--zone` clause of the base command.
 * @return [int] The exit code of the run.
 */
int runResumeCase( const std::filesystem::path& dir, const std::string& words, bool with_zone = true ) {
    std::filesystem::remove_all( dir );
    std::filesystem::create_directories( dir );
    const char* backend = std::getenv( "PHOENIX_TEST_BACKEND" );
    const std::string cmd = "\"\"" + exePath().string() + "\" -headless --cli mute loglevel debug --system nlse2d g 1 --N 96 96 --L 47.5 47.5 --boundary periodic" +
                            " --envelope initial_state 1 add width 3 3 pos -8 -3 momenta 1.5 0.5 --solver rk4 fused --precision fp64 --backend " + ( backend ? backend : "cuda" ) +
                            " --process output not \"*\" --process output final psi type npy" + ( with_zone ? " --zone " + zoneText( 1, 30, 30, 66, 66 ) : std::string() ) + " " + words +
                            " --path \"" + dir.string() + "\" > \"" + ( dir / "run.log" ).string() + "\" 2>&1\"";
    return std::system( cmd.c_str() );
}

/**
 * @brief Whether two files have the same bytes.
 * @param[in] a [const std::filesystem::path&] First file.
 * @param[in] b [const std::filesystem::path&] Second file.
 * @return [bool] true when both exist and are identical.
 */
bool sameBytes( const std::filesystem::path& a, const std::filesystem::path& b ) {
    std::ifstream fa( a, std::ios::binary ), fb( b, std::ios::binary );
    if ( !fa || !fb ) return false;
    return std::vector<char>( ( std::istreambuf_iterator<char>( fa ) ), std::istreambuf_iterator<char>() ) ==
           std::vector<char>( ( std::istreambuf_iterator<char>( fb ) ), std::istreambuf_iterator<char>() );
}

/**
 * @brief Resume of a run with refinement zones from a `.phoenix` project (`--project import`): the projects carry the level cores in the patch format.
 * @param[in] scratch [const std::filesystem::path&] Work directory.
 * @note Run A is 40 steps; run B is 20 steps and exports a project; run C resumes it for the other 20. The base, the whole level atlas (rings included) and the patch file of C must equal those of A
 * bit for bit: the project stores the base and the cores as exact fp64 text and the levels are rebuilt from the cores (Solver::applyLevelCores()). A project saved without zones resumed into a zoned run falls
 * back to levels interpolated from the restored base and says so, and a project resumed under other zones than its cores belong to is refused before the run starts.
 */
void testResume( const std::filesystem::path& scratch ) {
    const std::filesystem::path root = scratch / "resume";
    const std::string whole = "--time " + number( 39.5 * kChangeDt ) + " step " + number( kChangeDt );
    const std::string half = "--time " + number( 19.5 * kChangeDt ) + " step " + number( kChangeDt );
    const std::filesystem::path project = root / "b" / "b.phoenix";

    runResumeCase( root / "a", whole );
    runResumeCase( root / "b", half + " --project export \"" + project.string() + "\"" );
    if ( !std::filesystem::exists( root / "a" / "psi.npy" ) || !std::filesystem::exists( project ) ) {
        check( false, "resume: the uninterrupted run or the project export produced no output" );
        return;
    }
    runResumeCase( root / "c", "--project import \"" + project.string() + "\" " + whole, false );
    check( sameBytes( root / "a" / "psi.npy", root / "c" / "psi.npy" ), "resume: the base of the resumed run equals the uninterrupted run bit for bit" );
    check( sameBytes( root / "a" / "level1_psi.npy", root / "c" / "level1_psi.npy" ), "resume: the level atlas (rings included) equals the uninterrupted run bit for bit" );
    check( sameBytes( root / "a" / "psi.patches.npz", root / "c" / "psi.patches.npz" ), "resume: the patch file equals the uninterrupted run bit for bit" );
    check( !logHas( root / "c", "interpolated from the restored base" ), "resume: a project with level cores is not interpolated" );

    const int refused = runResumeCase( root / "mismatch", "--project import \"" + project.string() + "\" " + whole + " --zone " + zoneText( 1, 70, 70, 90, 90 ), false );
    check( refused != 0 && !std::filesystem::exists( root / "mismatch" / "psi.npy" ) && logHas( root / "mismatch", "other refinement zones than the run's" ),
           "resume: a project resumed under other zones than its cores belong to is refused with a message" );

    const std::filesystem::path plain = root / "plain" / "plain.phoenix";
    runResumeCase( root / "plain", half + " --project export \"" + plain.string() + "\"", false );
    runResumeCase( root / "fallback", "--project import \"" + plain.string() + "\" " + whole + " --zone " + zoneText( 1, 30, 30, 66, 66 ), false );
    Field base, atlas;
    check( logHas( root / "fallback", "holds no refinement-zone level cores; the levels are interpolated from the restored base" ) && loadChange( root / "fallback", base, atlas ) && atlas.rows > 0 &&
               maxModulus( base ) > 0.0,
           "resume: a project without level cores resumes into a zoned run with levels interpolated from the base and says so" );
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
    testSystems( scratch );
    testInitialState( scratch );
    testFft( scratch );
    testRefusals( scratch );
    testZoneChange( scratch );
    testResume( scratch );
    std::printf( g_failures ? "zone runtime test: %d check(s) FAILED\n" : "zone runtime test: all checks passed\n", g_failures );
    return g_failures ? 1 : 0;
}
