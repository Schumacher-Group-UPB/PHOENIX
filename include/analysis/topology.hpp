#pragma once

/**
 * @file topology.hpp
 * @brief Phase-winding and vortex (topological charge) analysis.
 */

#include <vector>

#include "core/types.hpp"

namespace PHOENIX::Analysis {

/**
 * @brief Read-only view of a complex field on a uniform 2-D grid.
 * @note @p data is row-major (`data[row * n_c + col]`); @p x0 / @p y0 are the centre
 * of cell (0, 0), so cell centres sit at `x0 + col * dx`, `y0 + row * dy`.
 */
struct TopologyField {
    const Type::complex* data = nullptr; ///< row-major complex samples
    int    n_c = 0, n_r = 0;             ///< columns (x) / rows (y)
    double x0 = 0.0, y0 = 0.0;           ///< physical coord of cell (0,0) centre
    double dx = 1.0, dy = 1.0;           ///< grid spacing

    /**
     * @brief Whether the view holds a usable grid.
     * @return [bool] True when data is set and the grid is at least 2x2.
     */
    bool valid() const { return data != nullptr && n_c > 1 && n_r > 1; }
    /**
     * @brief Sample at grid column @p c / row @p r (no bounds check).
     * @param[in] c [int] Column index in [0, n_c).
     * @param[in] r [int] Row index in [0, n_r).
     * @return [const Type::complex&] Reference to the stored sample.
     */
    const Type::complex& at( int c, int r ) const {
        return data[(std::size_t)r * (std::size_t)n_c + (std::size_t)c];
    }
};

/**
 * @brief One detected phase singularity.
 */
struct Vortex {
    double x = 0.0, y = 0.0; ///< physical position (grid cell centre)
    int    charge = 0;       ///< topological charge (integer winding)
    double amp_min = 0.0;    ///< smallest corner amplitude of the candidate cluster
};

/**
 * @brief Topological charge (phase winding) around a circle, `∮dφ / 2π`.
 * The field is sampled bilinearly: nearest-neighbour lookup maps a small circle
 * onto few cells and aliases the phase of a strong core, reporting the wrong charge.
 * The loop is sampled at roughly half a grid step.
 * @param[in] f [const TopologyField&] Field to sample.
 * @param[in] cx [double] Circle centre x in physical coordinates.
 * @param[in] cy [double] Circle centre y in physical coordinates.
 * @param[in] radius [double] Circle radius in physical units.
 * @return [int] The winding rounded to the nearest integer; 0 when the field is invalid
 * or @p radius is not positive.
 */
int windingNumber( const TopologyField& f, double cx, double cy, double radius );

/**
 * @brief Locates phase singularities and their charges, by descending |charge|, then x, y.
 * Candidates come from the 2×2 plaquette circulation plus the node-diamond loop; each
 * cluster is refined with windingNumber() so charges past |m| = 1 resolve.
 *
 * A cell counts as a local amplitude minimum only when no neighbour is lower and one
 * is strictly higher, so flat regions contribute none while true dipping cores
 * always do; clustering buckets candidates into cells of side 2.5 grid steps and
 * compares only the 3x3 neighbourhood, keeping the pass near-linear.
 * @param[in] f [const TopologyField&] Field to scan.
 * @param[in] min_radius [int] Excludes sites within that many cells of the boundary.
 * @param[in] threshold [double] Rejects candidates whose minimum corner amplitude is >= it; <= 0 disables.
 * @param[in] min_dip [double] Requires the core to dip below the mean of a small surrounding ring; 0 disables.
 * @param[in] require_local_min [bool] Keeps only candidates whose lowest corner is a local amplitude minimum.
 * @param[in] min_size [int] Rejects clusters spanning fewer than that many cells; only meaningful above 1.
 * @return [std::vector<Vortex>] Vortices sorted by descending |charge|, then x, then y; empty for an invalid field.
 * @note Returns nothing when the candidate list exceeds 200000 entries, rather than
 * spending unbounded time on a degenerate field.
 */
std::vector<Vortex> findVortices( const TopologyField& f, int min_radius = 1,
                                  double threshold = 0.1, double min_dip = 0.0,
                                  bool require_local_min = false, int min_size = 0 );

}
