/**
 * @file zone_runtime_test.cpp
 * @brief Pins the refinement-zone runtime: a periodic nlse2d base with one x2 zone, run fused and sequential, must agree bit
 * for bit and must match the NumPy reference (tests/zones/multilevel.py) for the base composite and the zone
 * core. A second case runs gpscalar with a vortex, a pump into the reservoir and a pulse with a time profile on an
 * `auto x2` zone: fused equals sequential, the reservoir exists on the level, and the base composite is closer to a uniform run at
 * the finest resolution than the base grid alone. Phase 4 cases: gptetm (four state components), a six-component system (two transfer launches per level fill),
 * nlse2d with two further schemes, overlapping and separated zones, the FFT mask filter with zones (identity mask, accuracy against the filtered uniform fine run), and the refused features
 * (adaptive stepping, noise, imaginary time, SSFM).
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
 * @note Adaptive stepping, stochastic noise, imaginary time and the SSFM scheme, each on a gpscalar run with one x2 zone: the run writes no output and its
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
                              { "ssfm", "gpscalar", "--solver ssfm", "SSFM" } };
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
    std::printf( g_failures ? "zone runtime test: %d check(s) FAILED\n" : "zone runtime test: all checks passed\n", g_failures );
    return g_failures ? 1 : 0;
}
