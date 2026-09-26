#pragma once

/**
 * @file tracked_topology.hpp
 * @brief GUI-side bookkeeping for topological (vortex) tracks.
 *
 * The heavy lifting lives in the session's AnalysisEngine (the sampled charge /
 * vortex series). This model only maps engine entities to matrix-registry rows
 * for display and caches each track's LATEST vortices under the display lock,
 * so the matrix panels can draw vortex markers without racing the solver.
 */

#ifdef SFML_RENDER

#include <string>
#include <vector>

#include "analysis/topology.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/** @brief One topology track: engine entity + registry binding + overlay cache. */
struct TrackedTopology {
    int         matrix_idx = 0;  ///< index into the matrix registry
    int         engine_idx = -1; ///< index into the session's AnalysisEngine
    std::string matrix;         ///< declared matrix name (the engine key)
    std::string label;          ///< display label
    bool        enabled = true; ///< whether the track is plotted / overlaid
    std::vector<PHOENIX::Analysis::Vortex> latest; ///< latest vortices (overlay cache)
    double      latest_t = 0.0; ///< simulation time of the cached sample
};

/**
 * @brief All tracked topology series plus per-frame overlay caching.
 *
 * Registered engine entities are sampled by the solver thread on the `stats`
 * channel; sample() pulls each track's newest vortices under the display lock.
 */
class TrackedTopologySeries {
   public:
    std::vector<TrackedTopology> tracks;        ///< all tracked topology series
    bool                         show_overlay = true; ///< draw vortex markers on matrix panels

    /** @brief Append a track (the caller has already registered the engine entity). */
    void add( TrackedTopology t );

    /** @brief Cache the latest vortices of every track from the engine (locks display). */
    void sample( GuiContext& ctx );

    /** @brief First enabled track bound to @p matrix_name, or nullptr. */
    const TrackedTopology* forMatrix( const std::string& matrix_name ) const;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
