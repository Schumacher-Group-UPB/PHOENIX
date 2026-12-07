#pragma once

/**
 * @file boundary.hpp
 * @brief Per-axis boundary conditions: reflecting zero, periodic, absorber, Dirichlet value or Neumann flux.
 */

#include <charconv>
#include <cmath>
#include <string>

#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief Per-axis boundary condition kind. Values are used as kernel defines.
 */
enum class BoundaryKind : int {
    Zero = 0,     ///< Reflecting Dirichlet wall (fixed zero ghosts).
    Periodic = 1, ///< Periodic wrap.
    Absorber = 2, ///< Partially absorbing halo (coefficient 0..1).
    Dirichlet = 3, ///< Fixed wall value: every ghost cell holds `value`.
    Neumann = 4,   ///< Fixed outward normal derivative `value`: zero flux by default.
};

/**
 * @brief How the SSFM spectral domain continues a field across a wall, which makes the plain FFT diagonalise it.
 */
enum class SpectralExtension : int {
    Periodic = 0, ///< No continuation: the axis is a periodic box of its own length.
    Odd = 1,      ///< Odd reflection about the wall nodes, length 2 (n + 1): the FFT is the DST-I of a zero wall.
    Even = 2,     ///< Even reflection about the wall faces, length 2 n: the FFT is the DCT of a zero-flux wall.
};

/**
 * @brief One axis' boundary condition and, for Absorber, its coefficient.
 */
struct BoundarySpec {
    BoundaryKind kind = BoundaryKind::Zero; ///< Boundary kind applied to the axis.
    Type::real absorber = 0.0; ///< Absorbed fraction in [0,1]: 0 fills zero ghosts (the zero wall), 1 copies the adjacent interior cell (a lossless mirror), intermediate values are lossy (worst near 0.25).
    Type::real value = 0.0; ///< Dirichlet: the wall value. Neumann: the outward normal derivative, in field units per length unit. Unused by the other kinds.

    /**
     * @brief Member-wise equality.
     * @param[in] other [const BoundarySpec&] Condition to compare with.
     * @return [bool] true when kind, absorber coefficient and value all match.
     */
    bool operator==( const BoundarySpec& other ) const = default;

    /**
     * @brief True when the axis wraps periodically.
     * @return [bool] true when @c kind is @c Periodic.
     */
    bool isPeriodic() const { return kind == BoundaryKind::Periodic; }
    /**
     * @brief True when the axis is a partially absorbing halo.
     * @return [bool] true when @c kind is @c Absorber.
     */
    bool isAbsorber() const { return kind == BoundaryKind::Absorber; }
    /**
     * @brief True when the axis is a reflecting zero wall.
     * @return [bool] true when @c kind is @c Zero.
     */
    bool isZero() const { return kind == BoundaryKind::Zero; }
    /**
     * @brief True when the axis holds a fixed wall value.
     * @return [bool] true when @c kind is @c Dirichlet.
     */
    bool isDirichlet() const { return kind == BoundaryKind::Dirichlet; }
    /**
     * @brief True when the axis fixes the outward normal derivative.
     * @return [bool] true when @c kind is @c Neumann.
     */
    bool isNeumann() const { return kind == BoundaryKind::Neumann; }
    /**
     * @brief The wall rule the fused kernel applies to this axis' stage-input ghost cells.
     * @return [int] The `PHOENIX_WALL_*` numbering of halo_sync: 0 for a zero wall (also an absorber whose coefficient
     * rounds to 0 at the kernel's 1e-3 resolution), 2 for a lossy absorber, 3 for Dirichlet, 4 for Neumann; -1 for a
     * periodic axis, whose ghost cells are evolved redundantly instead of rewritten.
     */
    int fusedWallRule() const {
        if ( isPeriodic() ) return -1;
        if ( isAbsorber() ) return std::lround( (double)absorber * 1000.0 ) > 0 ? 2 : 0;
        if ( isDirichlet() ) return 3;
        return isNeumann() ? 4 : 0;
    }
    /**
     * @brief Whether a run with these two axes needs the fused kernel's Dirichlet or Neumann wall support.
     * @param[in] x [const BoundarySpec&] Column (x) boundary.
     * @param[in] y [const BoundarySpec&] Row (y) boundary.
     * @return [bool] true when each axis is a zero, Dirichlet or Neumann wall and at least one is a Dirichlet or
     * Neumann wall. A zero-only, periodic or absorber combination is handled by the plain wall rules and returns false.
     */
    static bool fusedValueWalls( const BoundarySpec& x, const BoundarySpec& y ) {
        const auto plain = []( const BoundarySpec& b ) { return b.isZero() || b.isDirichlet() || b.isNeumann(); };
        const auto value = []( const BoundarySpec& b ) { return b.isDirichlet() || b.isNeumann(); };
        return plain( x ) && plain( y ) && ( value( x ) || value( y ) );
    }

    /**
     * @brief The spectral continuation an SSFM step can apply on this axis.
     * @param[out] ext [SpectralExtension&] Written when the axis is supported.
     * @return [bool] true for periodic, a zero wall (`zero` or `dirichlet 0`) and a zero-flux wall (`neumann 0`); false
     * for an absorber and for any non-zero Dirichlet value or Neumann flux, which no FFT diagonalises.
     */
    bool spectralExtension( SpectralExtension& ext ) const {
        if ( isPeriodic() ) { ext = SpectralExtension::Periodic; return true; }
        if ( isZero() || ( isDirichlet() && value == 0.0 ) ) { ext = SpectralExtension::Odd; return true; }
        if ( isNeumann() && value == 0.0 ) { ext = SpectralExtension::Even; return true; }
        return false;
    }
};

/**
 * @brief Length of an axis of @p n cells in the SSFM spectral domain.
 * @param[in] ext [SpectralExtension] Continuation applied on the axis.
 * @param[in] n [Type::uint32] Interior cells on the axis.
 * @return [Type::uint32] n for periodic, 2 (n + 1) for odd, 2 n for even.
 */
inline Type::uint32 spectralLength( SpectralExtension ext, Type::uint32 n ) {
    switch ( ext ) {
        case SpectralExtension::Odd:  return 2 * ( n + 1 );
        case SpectralExtension::Even: return 2 * n;
        case SpectralExtension::Periodic: break;
    }
    return n;
}

/**
 * @brief Index of the first interior cell inside the extended axis.
 * @param[in] ext [SpectralExtension] Continuation applied on the axis.
 * @return [Type::uint32] 1 for odd, where index 0 is the wall node; 0 otherwise.
 */
inline Type::uint32 spectralOffset( SpectralExtension ext ) {
    return ext == SpectralExtension::Odd ? 1u : 0u;
}

/**
 * @brief The SSFM spectral domain of a run: the interior grid and its per-axis reflected extension.
 */
struct SpectralGrid {
    SpectralExtension x = SpectralExtension::Periodic; ///< Continuation of the column (x) axis.
    SpectralExtension y = SpectralExtension::Periodic; ///< Continuation of the row (y) axis.
    Type::uint32 n_c = 0;  ///< Interior columns.
    Type::uint32 n_r = 0;  ///< Interior rows.
    Type::uint32 cols = 0; ///< Columns of the spectral domain.
    Type::uint32 rows = 0; ///< Rows of the spectral domain.

    /**
     * @brief True when at least one axis is reflected, so the FFT runs on a larger grid than the field.
     * @return [bool] false for a fully periodic run, whose spectral domain is the field itself.
     */
    bool extended() const { return x != SpectralExtension::Periodic || y != SpectralExtension::Periodic; }
};

/**
 * @brief Builds the SSFM spectral domain for a run's boundaries.
 * @param[in] bx [const BoundarySpec&] Column (x) boundary.
 * @param[in] by [const BoundarySpec&] Row (y) boundary.
 * @param[in] n_c [Type::uint32] Interior columns.
 * @param[in] n_r [Type::uint32] Interior rows.
 * @return [SpectralGrid] The domain; an axis BoundarySpec::spectralExtension() rejects counts as periodic, since
 * SolverFactory::create() refuses such a run before any grid is built.
 */
inline SpectralGrid spectralGrid( const BoundarySpec& bx, const BoundarySpec& by, Type::uint32 n_c, Type::uint32 n_r ) {
    SpectralGrid g;
    g.n_c = n_c;
    g.n_r = n_r;
    bx.spectralExtension( g.x );
    by.spectralExtension( g.y );
    g.cols = spectralLength( g.x, n_c );
    g.rows = spectralLength( g.y, n_r );
    return g;
}

/**
 * @brief Canonical lowercase spelling of a boundary kind ("zero" | "periodic" | "absorber" | "dirichlet" | "neumann").
 * @param[in] k [BoundaryKind] Boundary kind to name.
 * @return [const char*] Lowercase name; "zero" for unrecognised values.
 */
inline const char* boundaryKindName( BoundaryKind k ) {
    switch ( k ) {
        case BoundaryKind::Periodic: return "periodic";
        case BoundaryKind::Absorber: return "absorber";
        case BoundaryKind::Dirichlet: return "dirichlet";
        case BoundaryKind::Neumann:  return "neumann";
        case BoundaryKind::Zero:     break;
    }
    return "zero";
}

/**
 * @brief Shortest decimal text that parses back to the same double.
 * @param[in] v [double] Value to print.
 * @return [std::string] Round-trip text of @p v.
 */
inline std::string boundaryValueText( double v ) {
    char buf[32];
    const auto r = std::to_chars( buf, buf + sizeof( buf ), v );
    return std::string( buf, r.ptr );
}

/**
 * @brief Format one axis the way `--boundary` accepts it (e.g. "absorber 0.5").
 * @param[in] s [const BoundarySpec&] Boundary condition of one axis.
 * @return [std::string] Text of the form "periodic", "zero", "absorber <coefficient>", "dirichlet <value>",
 * "neumann" (zero flux) or "neumann <flux>".
 */
inline std::string formatBoundarySpec( const BoundarySpec& s ) {
    if ( s.kind == BoundaryKind::Absorber )
        return std::string( "absorber " ) + std::to_string( (double)s.absorber );
    if ( s.kind == BoundaryKind::Dirichlet || ( s.kind == BoundaryKind::Neumann && s.value != 0.0 ) )
        return std::string( boundaryKindName( s.kind ) ) + " " + boundaryValueText( (double)s.value );
    return boundaryKindName( s.kind );
}

}

