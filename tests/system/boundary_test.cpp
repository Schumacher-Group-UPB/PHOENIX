/**
 * @file boundary_test.cpp
 * @brief Pins the boundary-condition value types: the `--boundary` spelling, the SSFM spectral continuation
 * and the wavenumber geometry that continuation implies.
 */

#include <cmath>
#include <complex>
#include <cstdio>
#include <numbers>
#include <string>
#include <vector>

#include "system/boundary.hpp"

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
 * @brief Builds a boundary spec; a function so the CHECK macro never sees a top-level comma.
 * @param[in] kind [BoundaryKind] Boundary kind.
 * @param[in] absorber [double] Absorber coefficient.
 * @param[in] value [double] Dirichlet value or Neumann flux.
 * @return [BoundarySpec] The spec.
 */
static BoundarySpec spec( BoundaryKind kind, double absorber = 0.0, double value = 0.0 ) {
    return BoundarySpec{ kind, absorber, value };
}

/**
 * @brief Pins the spelling `formatBoundarySpec` writes for every kind, which `--boundary` parses back.
 */
static void testFormat() {
    BoundarySpec s;
    CHECK( formatBoundarySpec( s ) == "zero", "default axis is the zero wall" );
    s.kind = BoundaryKind::Periodic;
    CHECK( formatBoundarySpec( s ) == "periodic", "periodic spelling" );
    s = spec( BoundaryKind::Dirichlet, 0.0, 0.5 );
    CHECK( formatBoundarySpec( s ) == "dirichlet 0.5", "dirichlet carries its value" );
    s.value = 0.1;
    CHECK( formatBoundarySpec( s ) == "dirichlet 0.1", "dirichlet value is the shortest round-trip text, not a fixed-decimal rounding" );
    s.value = -2.5e-7;
    CHECK( formatBoundarySpec( s ) == "dirichlet -2.5e-07", "dirichlet keeps small magnitudes" );
    s = spec( BoundaryKind::Neumann, 0.0, 0.0 );
    CHECK( formatBoundarySpec( s ) == "neumann", "zero-flux neumann has no value" );
    s.value = 0.25;
    CHECK( formatBoundarySpec( s ) == "neumann 0.25", "non-zero neumann carries its flux" );
    s = spec( BoundaryKind::Absorber, 0.5, 0.0 );
    CHECK( formatBoundarySpec( s ) == "absorber 0.500000", "absorber spelling is unchanged" );
    CHECK( BoundarySpec{} == BoundarySpec{}, "equal specs compare equal" );
    CHECK( !( spec( BoundaryKind::Neumann, 0.0, 0.1 ) == spec( BoundaryKind::Neumann, 0.0, 0.2 ) ),
           "specs differing in value compare unequal" );
}

/**
 * @brief Pins which axes the SSFM can realise and the extended grid it builds for them.
 */
static void testSpectralGrid() {
    SpectralExtension e = SpectralExtension::Periodic;
    CHECK( BoundarySpec{}.spectralExtension( e ) && e == SpectralExtension::Odd, "zero wall is an odd extension" );
    CHECK( spec( BoundaryKind::Dirichlet, 0.0, 0.0 ).spectralExtension( e ) && e == SpectralExtension::Odd, "dirichlet 0 is a zero wall" );
    CHECK( !spec( BoundaryKind::Dirichlet, 0.0, 0.5 ).spectralExtension( e ), "non-zero dirichlet has no FFT diagonalisation" );
    CHECK( spec( BoundaryKind::Neumann, 0.0, 0.0 ).spectralExtension( e ) && e == SpectralExtension::Even, "zero flux is an even extension" );
    CHECK( !spec( BoundaryKind::Neumann, 0.0, 0.1 ).spectralExtension( e ), "non-zero flux has no FFT diagonalisation" );
    CHECK( !spec( BoundaryKind::Absorber, 0.5, 0.0 ).spectralExtension( e ), "absorber has no FFT diagonalisation" );
    CHECK( spec( BoundaryKind::Periodic ).spectralExtension( e ) && e == SpectralExtension::Periodic, "periodic needs no extension" );

    const BoundarySpec zero, periodic = spec( BoundaryKind::Periodic ), flux = spec( BoundaryKind::Neumann );
    SpectralGrid g = spectralGrid( periodic, periodic, 400, 300 );
    CHECK( !g.extended() && g.cols == 400 && g.rows == 300, "a periodic box keeps its grid" );
    g = spectralGrid( zero, zero, 400, 300 );
    CHECK( g.extended() && g.cols == 802 && g.rows == 602, "zero walls extend to 2 (n + 1)" );
    g = spectralGrid( flux, periodic, 400, 300 );
    CHECK( g.extended() && g.cols == 800 && g.rows == 300, "zero-flux walls extend to 2 n, a periodic axis stays" );
    CHECK( spectralOffset( g.x ) == 0 && spectralOffset( SpectralExtension::Odd ) == 1, "the field starts after the wall node of an odd axis only" );
    CHECK( BoundarySpec::fusedValueWalls( zero, flux ) && !BoundarySpec::fusedValueWalls( zero, zero ) &&
               !BoundarySpec::fusedValueWalls( periodic, flux ) && !BoundarySpec::fusedValueWalls( spec( BoundaryKind::Absorber, 0.5 ), flux ),
           "value-wall support applies to zero, Dirichlet and Neumann axes with a value wall among them, never periodic or absorber" );
    CHECK( periodic.fusedWallRule() == -1 && zero.fusedWallRule() == 0 && flux.fusedWallRule() == 4 &&
               spec( BoundaryKind::Dirichlet ).fusedWallRule() == 3 && spec( BoundaryKind::Absorber, 0.5 ).fusedWallRule() == 2 &&
               spec( BoundaryKind::Absorber, 0.0 ).fusedWallRule() == 2 && spec( BoundaryKind::Absorber, 0.0004 ).fusedWallRule() == 2 &&
               spec( BoundaryKind::Absorber, 1.0 ).fusedWallRule() == 2,
           "fused wall rules follow the halo_sync numbering; every absorber coefficient in [0, 1] is rule 2 (no threshold), a periodic axis has none" );
}

/**
 * @brief Checks that the extended periodic box carries the wavenumbers of the wall modes.
 * A Dirichlet wall at the ghost cell leaves n interior cells between wall nodes (n + 1) cells apart, whose modes
 * are sin(pi m (j + 1) / (n + 1)); the odd extension has length 2 (n + 1), so its FFT index m must be exactly that
 * mode, i.e. k = pi m / ((n + 1) dx). The zero-flux modes cos(pi m (j + 1/2) / n) live on the length 2 n extension
 * with k = pi m / (n dx). A naive DFT of the extension must put all the weight of a mode on its own index.
 */
static void testExtensionWavenumbers() {
    const int n = 9;
    const auto dft = []( const std::vector<double>& x, int bin ) {
        std::complex<double> sum = 0.0;
        for ( size_t j = 0; j < x.size(); ++j )
            sum += x[j] * std::exp( std::complex<double>( 0.0, -2.0 * std::numbers::pi * double( bin ) * double( j ) / double( x.size() ) ) );
        return std::abs( sum );
    };
    for ( const int m : { 1, 3, 7 } ) {
        std::vector<double> odd( spectralLength( SpectralExtension::Odd, n ) );
        for ( int e = 0; e < int( odd.size() ); ++e ) odd[e] = std::sin( std::numbers::pi * m * e / double( n + 1 ) );
        CHECK( std::abs( odd[0] ) < 1e-12 && std::abs( odd[n + 1] ) < 1e-12, "the sine mode vanishes on both wall nodes of the odd extension" );
        CHECK( dft( odd, m ) > 0.99 * 0.5 * double( odd.size() ) && dft( odd, m + 1 ) < 1e-9, "a sine mode m is the FFT bin m of the odd extension" );

        std::vector<double> even( spectralLength( SpectralExtension::Even, n ) );
        for ( int e = 0; e < int( even.size() ); ++e ) even[e] = std::cos( std::numbers::pi * m * ( e + 0.5 ) / double( n ) );
        CHECK( dft( even, m ) > 0.99 * 0.5 * double( even.size() ) && dft( even, m + 1 ) < 1e-9, "a cosine mode m is the FFT bin m of the even extension" );
    }
}

/**
 * @brief Runs every boundary case and returns non-zero on any failed check.
 * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testFormat();
    testSpectralGrid();
    testExtensionWavenumbers();
    std::printf( "\n%d/%d checks passed.\n", g_checks - g_failures, g_checks );
    return g_failures == 0 ? 0 : 1;
}
