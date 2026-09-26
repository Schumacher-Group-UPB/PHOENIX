#pragma once

/**
 * @file topology.hpp
 * @brief Phase-winding and vortex (topological-charge) analysis for PHOENIX::Analysis.
 *
 * Host-only and backend-neutral. Ports the reference algorithms from the Python
 * companion toolkit (`pyphoenix/analysis/profiles.py`): `winding_number` and
 * `find_vortices`. Operates on a plain row-major complex grid view
 * (index = row * n_c + col), so it is reusable and testable outside the engine.
 */

#include <vector>

#include "core/types.hpp"

namespace PHOENIX::Analysis {

/**
 * @brief Read-only view of a complex field on a uniform 2-D grid.
 *
 * `data` is row-major: element (col, row) is `data[row * n_c + col]`. `x0`/`y0`
 * are the physical coordinates of the CENTRE of cell (0, 0); cell centres are
 * `x0 + col * dx`, `y0 + row * dy`.
 */
struct TopologyField {
    const Type::complex* data = nullptr; ///< row-major complex samples
    int    n_c = 0, n_r = 0;             ///< columns (x) / rows (y)
    double x0 = 0.0, y0 = 0.0;           ///< physical coord of cell (0,0) centre
    double dx = 1.0, dy = 1.0;           ///< grid spacing

    /** @brief Whether the view holds a usable grid. */
    bool valid() const { return data != nullptr && n_c > 1 && n_r > 1; }
    /** @brief Sample at grid column @p c / row @p r (no bounds check). */
    const Type::complex& at( int c, int r ) const {
        return data[(std::size_t)r * (std::size_t)n_c + (std::size_t)c];
    }
};

/** @brief One detected phase singularity. */
struct Vortex {
    double x = 0.0, y = 0.0; ///< physical position (grid cell centre)
    int    charge = 0;       ///< topological charge (integer winding)
    double amp_min = 0.0;    ///< smallest corner amplitude of the candidate cluster
};

/**
 * @brief Topological charge (phase winding) around a circle.
 *
 * Samples the field on @p radius around (@p cx, @p cy) and sums the wrapped
 * phase increments, `∮dφ / 2π`, rounded to the nearest integer. Returns 0 for an
 * invalid field or a non-positive radius.
 */
int windingNumber( const TopologyField& f, double cx, double cy, double radius );

/**
 * @brief Locate phase singularities and their charges.
 *
 * Candidates come from the 2×2 plaquette circulation plus the node-diamond loop
 * (a singularity sitting exactly on a grid point). Each candidate cluster is
 * refined with windingNumber() on a small circle, which resolves charges past
 * |m| = 1. @p min_radius excludes sites within that many cells of the boundary;
 * @p threshold rejects candidates whose minimum corner amplitude is >= it
 * (<= 0 disables the check). @p min_dip (> 0) additionally requires the core
 * amplitude to dip below the mean amplitude of a small ring around it, which
 * rejects the phase noise a near-empty field produces away from the real cores.
 * @p require_local_min additionally accepts a candidate only when its lowest
 * corner is a local minimum of the amplitude field — the defining property of a
 * vortex core — which is the most effective filter against flat-region noise.
 * @p min_size (> 1) rejects clusters whose bounding box spans fewer than that
 * many cells, i.e. isolated single-cell specks. Results are sorted by
 * descending |charge|, then x, y.
 */
std::vector<Vortex> findVortices( const TopologyField& f, int min_radius = 1,
                                  double threshold = 0.1, double min_dip = 0.0,
                                  bool require_local_min = false, int min_size = 0 );

} // namespace PHOENIX::Analysis
