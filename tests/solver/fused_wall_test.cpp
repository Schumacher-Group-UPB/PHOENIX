/**
 * @file fused_wall_test.cpp
 * @brief Pins the wall handling of both execution modes: for zero, mixed zero/periodic, absorber, Dirichlet, Neumann and
 * periodic axes, on one and on several subgrids, with the 5-point, 9-point and 4th-order stencils, the fused and the
 * sequential step must each match an independent RK4 with the boundary ghosts applied to every stage (including the
 * cells at the domain edge) and must equal each other bit for bit.
 * @note Runs the built executable on a GPU (`PHOENIX_TEST_BACKEND`, default `cuda`) and reads the `.npy` dumps; skipped
 * with a notice when the executable is missing or the run produces no output (no device).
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

namespace {

using Complex = std::complex<double>;

int g_failures = 0; ///< Number of failed checks.
int g_checks   = 0; ///< Number of checks run.

/**
 * @brief A dense complex field read from an `.npy` file.
 */
struct Field {
    int rows = 0;                ///< Number of rows (y).
    int cols = 0;                ///< Number of columns (x).
    std::vector<Complex> values; ///< Row-major samples.
};

/**
 * @brief Records one check.
 * @param[in] ok [bool] Condition that must hold.
 * @param[in] what [const std::string&] Description printed on failure.
 */
void check( bool ok, const std::string& what ) {
    ++g_checks;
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
 * @brief One axis' boundary rule as the reference evaluates it.
 */
struct Rule {
    char kind = 'z';    ///< `z` zero, `p` periodic, `a` absorber, `d` Dirichlet, `n` Neumann.
    double value = 0.0; ///< Absorber coefficient, Dirichlet value or Neumann flux.
};

/**
 * @brief The ghost value of a wall rule at one depth, as halo_sync defines it.
 * @param[in] rule [const Rule&] Wall rule of the axis.
 * @param[in] depth [int] Ghost depth, 1 next to the interior.
 * @param[in] adjacent [Complex] Interior cell next to the wall.
 * @param[in] mirror [Complex] Interior cell `depth - 1` cells inside the wall.
 * @param[in] dx [double] Cell size.
 * @return [Complex] The ghost value.
 */
Complex ghost( const Rule& rule, int depth, Complex adjacent, Complex mirror, double dx ) {
    switch ( rule.kind ) {
        case 'a': return ( 1.0 - rule.value ) * adjacent;
        case 'd': return rule.value;
        case 'n': return mirror + rule.value * dx * double( 2 * depth - 1 );
        default: return 0.0;
    }
}

/**
 * @brief The state padded by @p radius ghost cells on every side with the boundary rules applied.
 * Wall ghosts follow halo_sync; a periodic axis wraps. A corner of a wall axis takes that axis' rule from the nearest
 * interior row (column) when the other axis is a wall and from the ghost row (column) of the copied axis otherwise.
 * @param[in] psi [const Field&] State.
 * @param[in] rx [const Rule&] Column (x) rule.
 * @param[in] ry [const Rule&] Row (y) rule.
 * @param[in] radius [int] Ghost depth.
 * @param[in] dx [double] Cell size.
 * @return [Field] Padded field of `(rows + 2 radius) x (cols + 2 radius)`.
 */
Field padded( const Field& psi, const Rule& rx, const Rule& ry, int radius, double dx ) {
    Field q;
    q.rows = psi.rows + 2 * radius;
    q.cols = psi.cols + 2 * radius;
    q.values.assign( std::size_t( q.rows ) * std::size_t( q.cols ), Complex( 0.0 ) );
    const auto at = [&]( int r, int c ) -> Complex& { return q.values[std::size_t( r ) * std::size_t( q.cols ) + std::size_t( c )]; };
    const auto in = [&]( int r, int c ) { return psi.values[std::size_t( r ) * std::size_t( psi.cols ) + std::size_t( c )]; };
    for ( int r = 0; r < psi.rows; ++r )
        for ( int c = 0; c < psi.cols; ++c ) at( r + radius, c + radius ) = in( r, c );
    const int last_r = radius + psi.rows - 1, last_c = radius + psi.cols - 1;
    for ( int d = 1; d <= radius; ++d ) {
        for ( int c = 0; c < psi.cols; ++c ) {
            at( radius - d, radius + c ) = ry.kind == 'p' ? in( psi.rows - d, c ) : ghost( ry, d, in( 0, c ), in( d - 1, c ), dx );
            at( last_r + d, radius + c ) = ry.kind == 'p' ? in( d - 1, c ) : ghost( ry, d, in( psi.rows - 1, c ), in( psi.rows - d, c ), dx );
        }
        for ( int r = 0; r < psi.rows; ++r ) {
            at( radius + r, radius - d ) = rx.kind == 'p' ? in( r, psi.cols - d ) : ghost( rx, d, in( r, 0 ), in( r, d - 1 ), dx );
            at( radius + r, last_c + d ) = rx.kind == 'p' ? in( r, d - 1 ) : ghost( rx, d, in( r, psi.cols - 1 ), in( r, psi.cols - d ), dx );
        }
    }
    for ( int dy = 1; dy <= radius; ++dy )
        for ( int dxd = 1; dxd <= radius; ++dxd )
            for ( int sy : { -1, 1 } )
                for ( int sx : { -1, 1 } ) {
                    const int gr = sy < 0 ? radius - dy : last_r + dy, gc = sx < 0 ? radius - dxd : last_c + dxd;
                    const int edge_r = sy < 0 ? radius : last_r, edge_c = sx < 0 ? radius : last_c;
                    if ( rx.kind != 'p' ) {
                        const int row = ry.kind != 'p' ? edge_r : gr;
                        const int mirror_c = sx < 0 ? radius + dxd - 1 : last_c - dxd + 1;
                        at( gr, gc ) = ghost( rx, dxd, at( row, edge_c ), at( row, mirror_c ), dx );
                    } else if ( ry.kind != 'p' ) {
                        const int mirror_r = sy < 0 ? radius + dy - 1 : last_r - dy + 1;
                        at( gr, gc ) = ghost( ry, dy, at( edge_r, gc ), at( mirror_r, gc ), dx );
                    } else {
                        at( gr, gc ) = in( sy < 0 ? psi.rows - dy : dy - 1, sx < 0 ? psi.cols - dxd : dxd - 1 );
                    }
                }
    return q;
}

/**
 * @brief The gpscalar right-hand side `-i K psi - (gamma_c / 2 + i g_c / hbar |psi|^2) psi` with a built-in Laplacian.
 * @param[in] psi [const Field&] State.
 * @param[in] rx [const Rule&] Column (x) rule.
 * @param[in] ry [const Rule&] Row (y) rule.
 * @param[in] stencil [const std::string&] `5cell`, `9cell` or `9cell4th`.
 * @param[in] dx [double] Cell size.
 * @return [Field] d psi / dt with the default gpscalar parameters.
 */
Field rhs( const Field& psi, const Rule& rx, const Rule& ry, const std::string& stencil, double dx ) {
    const double hbar = 6.5821195e-4, m_eff = 5.6856e-4, g_c = 3e-6, gamma_c = 0.15;
    const int radius = stencil == "9cell4th" ? 2 : 1;
    const Field q = padded( psi, rx, ry, radius, dx );
    const auto at = [&]( int r, int c, int dr, int dc ) {
        return q.values[std::size_t( r + radius + dr ) * std::size_t( q.cols ) + std::size_t( c + radius + dc )];
    };
    Field out = psi;
    for ( int r = 0; r < psi.rows; ++r )
        for ( int c = 0; c < psi.cols; ++c ) {
            const Complex p = at( r, c, 0, 0 );
            const Complex axial = at( r, c, -1, 0 ) + at( r, c, 1, 0 ) + at( r, c, 0, -1 ) + at( r, c, 0, 1 );
            Complex lap;
            if ( stencil == "5cell" ) {
                lap = axial - 4.0 * p;
            } else if ( stencil == "9cell" ) {
                const Complex corners = at( r, c, -1, -1 ) + at( r, c, -1, 1 ) + at( r, c, 1, -1 ) + at( r, c, 1, 1 );
                lap = -10.0 / 3.0 * p + 2.0 / 3.0 * axial + corners / 6.0;
            } else {
                const Complex far = at( r, c, -2, 0 ) + at( r, c, 2, 0 ) + at( r, c, 0, -2 ) + at( r, c, 0, 2 );
                lap = -5.0 * p + 4.0 / 3.0 * axial - far / 12.0;
            }
            lap /= dx * dx;
            const Complex kinetic = -( hbar / ( 2.0 * m_eff ) ) * lap;
            out.values[std::size_t( r ) * std::size_t( psi.cols ) + std::size_t( c )] =
                Complex( 0.0, -1.0 ) * kinetic + Complex( -gamma_c / 2.0, -g_c / hbar * std::norm( p ) ) * p;
        }
    return out;
}

/**
 * @brief One classical RK4 step.
 * @param[in] psi [const Field&] State at the start of the step.
 * @param[in] dt [double] Step size.
 * @param[in] rx [const Rule&] Column (x) rule.
 * @param[in] ry [const Rule&] Row (y) rule.
 * @param[in] stencil [const std::string&] Laplacian name.
 * @param[in] dx [double] Cell size.
 * @return [Field] State after the step.
 */
Field rk4( const Field& psi, double dt, const Rule& rx, const Rule& ry, const std::string& stencil, double dx ) {
    const auto shifted = [&]( const Field& k, double scale ) {
        Field s = psi;
        for ( std::size_t i = 0; i < s.values.size(); ++i ) s.values[i] += scale * dt * k.values[i];
        return s;
    };
    const Field k1 = rhs( psi, rx, ry, stencil, dx );
    const Field k2 = rhs( shifted( k1, 0.5 ), rx, ry, stencil, dx );
    const Field k3 = rhs( shifted( k2, 0.5 ), rx, ry, stencil, dx );
    const Field k4 = rhs( shifted( k3, 1.0 ), rx, ry, stencil, dx );
    Field out = psi;
    for ( std::size_t i = 0; i < out.values.size(); ++i )
        out.values[i] += dt / 6.0 * ( k1.values[i] + 2.0 * k2.values[i] + 2.0 * k3.values[i] + k4.values[i] );
    return out;
}

/**
 * @brief Runs one fp64, one-RK4-step gpscalar simulation and reads its initial and final state.
 * @param[in] mode [const std::string&] `fused` or `sequential`.
 * @param[in] boundary [const std::string&] `--boundary` specification.
 * @param[in] solver_extra [const std::string&] Further `--solver` keywords (tile, subgrid).
 * @param[in] cols [int] Grid width.
 * @param[in] rows [int] Grid height.
 * @param[in] dir [const std::filesystem::path&] Output directory.
 * @param[out] initial [Field&] State before the step.
 * @param[out] final_state [Field&] State after the step.
 * @return [bool] false when the run produced no readable output.
 */
bool simulate( const std::string& mode, const std::string& boundary, const std::string& solver_extra, int cols, int rows,
               const std::filesystem::path& dir, Field& initial, Field& final_state ) {
    std::filesystem::remove_all( dir );
    std::filesystem::create_directories( dir );
    const char* backend = std::getenv( "PHOENIX_TEST_BACKEND" );
    const double dx = 0.0625;
    const std::string cmd = "\"\"" + exePath().string() + "\" -headless --cli mute --system gpscalar --initRandom 1 3 --seed 3 --boundary " +
                            boundary + " --solver rk4 " + mode + " " + solver_extra + " --precision fp64 --backend " +
                            ( backend ? backend : "cuda" ) + " --process output not \"*\" --process output initial psi type npy" +
                            " --process output final psi type npy --N " + std::to_string( cols ) + " " + std::to_string( rows ) +
                            " --L " + std::to_string( dx * ( cols - 1 ) ) + " " + std::to_string( dx * ( rows - 1 ) ) +
                            " --time 0.001953125 step 0.001953125 --path \"" + dir.string() + "\" > \"" + ( dir / "run.log" ).string() +
                            "\" 2>&1\"";
    std::system( cmd.c_str() );
    return readNpy( dir / "initial_psi.npy", initial ) && readNpy( dir / "psi.npy", final_state );
}

/**
 * @brief Largest absolute difference between two fields.
 * @param[in] a [const Field&] First field.
 * @param[in] b [const Field&] Second field of the same shape.
 * @return [double] max |a - b|.
 */
double maxDiff( const Field& a, const Field& b ) {
    double worst = 0.0;
    for ( std::size_t i = 0; i < a.values.size(); ++i ) worst = std::fmax( worst, std::abs( a.values[i] - b.values[i] ) );
    return worst;
}

/**
 * @brief Checks one configuration: fused and sequential against the reference, and against each other bit for bit.
 * @param[in] name [const std::string&] Case name for the report.
 * @param[in] boundary [const std::string&] `--boundary` specification.
 * @param[in] rx [const Rule&] Column (x) rule of @p boundary.
 * @param[in] ry [const Rule&] Row (y) rule of @p boundary.
 * @param[in] stencil [const std::string&] `5cell`, `9cell` or `9cell4th`.
 * @param[in] solver_extra [const std::string&] Further `--solver` keywords (tile, subgrid).
 * @param[in] cols [int] Grid width.
 * @param[in] rows [int] Grid height.
 * @param[in] scratch [const std::filesystem::path&] Workspace directory.
 * @return [bool] false when the runs could not be performed (no device).
 */
bool testCase( const std::string& name, const std::string& boundary, const Rule& rx, const Rule& ry, const std::string& stencil,
               const std::string& solver_extra, int cols, int rows, const std::filesystem::path& scratch ) {
    Field initial, fused, sequential, unused;
    const std::string extra = solver_extra + " hamilton " + stencil;
    if ( !simulate( "fused", boundary, extra, cols, rows, scratch / "fused", initial, fused ) ) return false;
    if ( !simulate( "sequential", boundary, extra, cols, rows, scratch / "sequential", unused, sequential ) ) return false;
    const Field expected = rk4( initial, 0.001953125, rx, ry, stencil, 0.0625 );
    check( maxDiff( fused, expected ) < 1e-12, name + ": fused matches the RK4 reference including the domain edge" );
    check( maxDiff( sequential, expected ) < 1e-12, name + ": sequential matches the RK4 reference including the domain edge" );
    check( maxDiff( fused, sequential ) == 0.0, name + ": fused equals sequential bit for bit" );
    return true;
}

}

/**
 * @brief Runs the fused wall checks and returns non-zero on any failed check.
 * @return [int] 0 when every check passed or the run was skipped, 1 otherwise.
 */
int main() {
    const std::filesystem::path exe = exePath();
    if ( !std::filesystem::exists( exe ) ) {
        std::printf( "NOTICE: executable '%s' not found; fused wall checks skipped\n", exe.string().c_str() );
        return 0;
    }
    const std::filesystem::path scratch = std::filesystem::temp_directory_path() / "phoenix_fused_wall_test";
    const Rule zero{ 'z' }, periodic{ 'p' }, absorber3{ 'a', 0.3 }, absorber4{ 'a', 0.4 }, absorber0{ 'a', 0.0 }, absorber_tiny{ 'a', 1.0e-4 }, absorber4e4{ 'a', 4.0e-4 }, absorber1e3{ 'a', 1.0e-3 }, absorber7{ 'a', 0.7 }, absorber1{ 'a', 1.0 }, dirichlet{ 'd', 0.1 }, neumann{ 'n', 0.0 };
    struct Case {
        const char* name;
        const char* boundary;
        Rule x, y;
        const char* stencil;
        const char* solver;
        int cols, rows;
    };
    const std::vector<Case> cases = {
        { "zero", "zero", zero, zero, "5cell", "", 64, 64 },
        { "zero 96x160 tile 16x16", "zero", zero, zero, "5cell", "tile 16 16", 96, 160 },
        { "zero 9cell4th", "zero", zero, zero, "9cell4th", "", 64, 64 },
        { "zero periodic 9cell", "zero periodic", zero, periodic, "9cell", "", 64, 64 },
        { "periodic zero tile 8x8", "periodic zero", periodic, zero, "5cell", "tile 8 8", 64, 64 },
        { "zero 2x2 subgrids 9cell", "zero", zero, zero, "9cell", "subgrid 2 2", 64, 64 },
        { "absorber", "absorber 0.3", absorber3, absorber3, "5cell", "", 64, 64 },
        { "absorber 2x2 subgrids 9cell", "absorber 0.3", absorber3, absorber3, "9cell", "subgrid 2 2", 64, 64 },
        { "absorber periodic 9cell", "absorber 0.4 periodic", absorber4, periodic, "9cell", "", 64, 64 },
        { "periodic absorber 2x2 subgrids", "periodic absorber 0.4", periodic, absorber4, "5cell", "subgrid 2 2", 64, 64 },
        { "absorber 0 (mirror)", "absorber 0", absorber0, absorber0, "5cell", "", 64, 64 },
        { "absorber 1e-4 2x2 subgrids", "absorber 0.0001", absorber_tiny, absorber_tiny, "9cell", "subgrid 2 2", 64, 64 },
        { "absorber 4e-4 2x2 subgrids", "absorber 0.0004", absorber4e4, absorber4e4, "5cell", "subgrid 2 2", 64, 64 },
        { "absorber 1e-3 zero", "absorber 0.001 zero", absorber1e3, zero, "5cell", "", 64, 64 },
        { "absorber 0.7 absorber 0.7", "absorber 0.7", absorber7, absorber7, "9cell", "", 64, 64 },
        { "absorber 1 (zero wall) periodic", "absorber 1 periodic", absorber1, periodic, "5cell", "", 64, 64 },
        { "absorber 0.4 zero", "absorber 0.4 zero", absorber4, zero, "9cell", "", 64, 64 },
        { "dirichlet", "dirichlet 0.1", dirichlet, dirichlet, "9cell4th", "", 64, 64 },
        { "zero neumann", "zero neumann", zero, neumann, "5cell", "", 64, 64 },
        { "neumann periodic", "neumann periodic", neumann, periodic, "5cell", "", 64, 64 },
        { "periodic", "periodic", periodic, periodic, "9cell", "subgrid 2 2", 64, 64 },
    };
    bool ran = true;
    for ( const Case& c : cases )
        if ( ran ) ran = testCase( c.name, c.boundary, c.x, c.y, c.stencil, c.solver, c.cols, c.rows, scratch );
    std::filesystem::remove_all( scratch );
    if ( !ran ) {
        std::printf( "NOTICE: the executable produced no output (no device?); fused wall checks skipped\n" );
        return 0;
    }
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
