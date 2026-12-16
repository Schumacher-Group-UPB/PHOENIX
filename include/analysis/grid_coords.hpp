#pragma once

/**
 * @file grid_coords.hpp
 * @brief The solver's grid-point coordinate convention, shared by every analysis position.
 */

namespace PHOENIX::Analysis {

/**
 * @brief Physical coordinates of the nodes along one axis.
 * The grid is node-centred: node @c i sits at `x0 + i * step` with `x0 = -L/2` and `step = L / (N - 1)`, so the
 * first and last node lie on the box edges. This is the convention of the solver and of `Envelope::calculate()`;
 * every position the analysis reports (vortex cores, cut coordinates, kymograph tracks, observable coordinates)
 * uses it.
 */
struct GridAxis {
    double origin = 0.0; ///< Coordinate of node 0 (`-L/2`).
    double step = 1.0;   ///< Spacing between neighbouring nodes (`L / (N - 1)`).

    /**
     * @brief Builds the axis of @p n nodes spanning @p length.
     * @param[in] length [double] Physical extent L [mum]; zero or negative means unknown, and the extent falls back to @p n (unit spacing times the node count).
     * @param[in] n [int] Number of nodes along the axis.
     * @return [GridAxis] The axis; a single node gets unit spacing.
     */
    static GridAxis of( double length, int n ) {
        const double extent = length > 0.0 ? length : (double)n;
        GridAxis a;
        a.origin = -extent / 2.0;
        a.step = n > 1 ? extent / ( n - 1 ) : 1.0;
        return a;
    }

    /**
     * @brief Coordinate of node @p i.
     * @param[in] i [double] Node index; fractional values interpolate.
     * @return [double] `origin + i * step` [mum].
     */
    double at( double i ) const { return origin + i * step; }
};

}
