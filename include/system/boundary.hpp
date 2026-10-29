#pragma once

/**
 * @file boundary.hpp
 * @brief Per-axis boundary conditions: reflecting zero, periodic, or absorber.
 *
 * The historical model was one `bool periodic` per axis, so `zero` was the only
 * alternative and it was implemented by zeroing the halo. That is not a
 * unitary Dirichlet wall: the RK stages evolve into the halo band and the next
 * plan head throws those values away, so amplitude that reaches the wall leaks
 * out (about 14 % per wall hit in the unit example). This type makes the
 * distinction explicit:
 *
 *   Zero      reflecting Dirichlet wall (fixed zero ghosts, norm-conserving)
 *   Periodic  wrap-around (the 5-point stencil's periodic extension)
 *   Absorber  partially absorbing (impedance/Robin) wall: the ghost is
 *             `(1 - coefficient)` times the boundary-adjacent interior value,
 *             held fixed for the step. 0 is a Neumann mirror and 1 a Dirichlet
 *             mirror (both lossless); intermediate values are lossy, strongest
 *             around 0.25. It is a one-cell impedance boundary, not a sponge.
 *
 * Host-only and backend-neutral.
 */

#include <string>

#include "core/types.hpp"

namespace PHOENIX {

/** @brief Per-axis boundary condition kind. Values are used as kernel defines. */
enum class BoundaryKind : int {
    Zero = 0,     ///< Reflecting Dirichlet wall (fixed zero ghosts).
    Periodic = 1, ///< Periodic wrap.
    Absorber = 2, ///< Partially absorbing halo (coefficient 0..1).
};

/** @brief One axis' boundary condition and, for Absorber, its coefficient. */
struct BoundarySpec {
    BoundaryKind kind = BoundaryKind::Zero;
    Type::real absorber = 0.0; ///< Absorbed fraction per step in [0, 1] (Absorber only).

    bool isPeriodic() const { return kind == BoundaryKind::Periodic; }
    bool isAbsorber() const { return kind == BoundaryKind::Absorber; }
    bool isZero() const { return kind == BoundaryKind::Zero; }
};

/** @brief Canonical lowercase spelling of a boundary kind ("zero" | "periodic" | "absorber"). */
inline const char* boundaryKindName( BoundaryKind k ) {
    switch ( k ) {
        case BoundaryKind::Periodic: return "periodic";
        case BoundaryKind::Absorber: return "absorber";
        case BoundaryKind::Zero:     break;
    }
    return "zero";
}

/** @brief Format one axis the way `--boundary` accepts it (e.g. "absorber 0.5"). */
inline std::string formatBoundarySpec( const BoundarySpec& s ) {
    if ( s.kind == BoundaryKind::Absorber )
        return std::string( "absorber " ) + std::to_string( (double)s.absorber );
    return boundaryKindName( s.kind );
}

} // namespace PHOENIX
