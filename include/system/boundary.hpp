#pragma once

/**
 * @file boundary.hpp
 * @brief Per-axis boundary conditions: reflecting zero, periodic, or absorber.
 */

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
};

/**
 * @brief One axis' boundary condition and, for Absorber, its coefficient.
 */
struct BoundarySpec {
    BoundaryKind kind = BoundaryKind::Zero; ///< Boundary kind applied to the axis.
    Type::real absorber = 0.0; ///< Absorbed fraction in [0,1]: 0 is a lossless Neumann mirror, 1 a lossless Dirichlet mirror, intermediate values lossy (worst near 0.25).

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
};

/**
 * @brief Canonical lowercase spelling of a boundary kind ("zero" | "periodic" | "absorber").
 * @param[in] k [BoundaryKind] Boundary kind to name.
 * @return [const char*] Lowercase name; "zero" for unrecognised values.
 */
inline const char* boundaryKindName( BoundaryKind k ) {
    switch ( k ) {
        case BoundaryKind::Periodic: return "periodic";
        case BoundaryKind::Absorber: return "absorber";
        case BoundaryKind::Zero:     break;
    }
    return "zero";
}

/**
 * @brief Format one axis the way `--boundary` accepts it (e.g. "absorber 0.5").
 * @param[in] s [const BoundarySpec&] Boundary condition of one axis.
 * @return [std::string] Text of the form "periodic", "zero" or "absorber <coefficient>".
 */
inline std::string formatBoundarySpec( const BoundarySpec& s ) {
    if ( s.kind == BoundaryKind::Absorber )
        return std::string( "absorber " ) + std::to_string( (double)s.absorber );
    return boundaryKindName( s.kind );
}

}

