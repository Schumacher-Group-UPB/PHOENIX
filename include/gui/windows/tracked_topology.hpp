#pragma once

/**
 * @file tracked_topology.hpp
 * @brief GUI-side bookkeeping for topological (vortex) tracks.
 *
 * The heavy lifting lives in the session's AnalysisEngine. This model only maps engine
 * entities to matrix-registry rows for display and caches each track's latest vortices
 * under the display lock, so matrix panels can draw vortex markers without racing the
 * solver.
 */

#ifdef SFML_RENDER

#include <string>
#include <vector>

#include "analysis/topology.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief One topology track: engine entity + registry binding + overlay cache.
 */
struct TrackedTopology {
    int         matrix_idx = 0;  ///< index into the matrix registry
    int         engine_idx = -1; ///< index into the session's AnalysisEngine
    std::string matrix;         ///< declared matrix name (the engine key)
    std::string label;          ///< display label
    bool        enabled = true; ///< whether the track is plotted / overlaid
    double      center_x = 0.0, center_y = 0.0; ///< tracked region centre (physical)
    double      radius   = 0.0; ///< tracked region radius (0 = whole grid)
    std::vector<PHOENIX::Analysis::Vortex> latest; ///< latest vortices (overlay cache)
    double      latest_t      = 0.0; ///< simulation time of the cached sample
    double      latest_charge = 0.0; ///< net charge inside the region at the last sample
    int         latest_count  = 0;   ///< vortices inside the region at the last sample
};

/**
 * @brief All tracked topology series plus per-frame overlay caching.
 * @note Registered engine entities are sampled by the solver thread on the `stats`
 * channel; sample() pulls each track's newest vortices under the display lock.
 */
class TrackedTopologySeries {
   public:
    std::vector<TrackedTopology> tracks;        ///< all tracked topology series
    bool                         show_overlay = false; ///< draw vortex markers on matrix panels; off by default because a noisy early state holds hundreds of vortices
    int                          max_labels   = 50;    ///< a matrix panel draws the charge label of each vortex only while a track has at most this many

    /**
     * @brief Append a track (the caller has already registered the engine entity).
     * @param[in] t [TrackedTopology] Track to append.
     */
    void add( TrackedTopology t );

    /**
     * @brief Create a topology track end-to-end: pause, register the engine entity,
     *        append the GUI bookkeeping and open the Topology window.
     * The engine call runs under ScopedSolverPause plus the display lock; the GUI row
     * is appended only after both are released.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the analysis engine, solver control and windows.
     * @param[in] matrix_idx [int] Index of the matrix in the matrix registry.
     * @param[in] matrix_name [const std::string&] Declared matrix name, used as the engine key.
     * @param[in] label [const std::string&] Display label.
     * @param[in] cx [double] Physical x coordinate of the region centre.
     * @param[in] cy [double] Physical y coordinate of the region centre.
     * @param[in] radius [double] Region radius in physical units; 0 selects the whole grid.
     * @return [int] Engine index of the new track, or -1 when no analysis engine is running.
     */
    int create( GuiContext& ctx, int matrix_idx, const std::string& matrix_name,
                const std::string& label, double cx, double cy, double radius );

    /**
     * @brief Remove engine track @p engine_idx (and its GUI entry). Pauses, drops the
     *        engine entity, erases the model row and renumbers the survivors.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the analysis engine and solver control.
     * @param[in] engine_idx [int] Engine index of the track to remove.
     * @return [bool] false when the engine had no such track, in which case nothing is erased.
     */
    bool remove( GuiContext& ctx, int engine_idx );

    /**
     * @brief Update a track's region/label after an in-place engine edit (by engine index).
     * @param[in] engine_idx [int] Engine index of the track to update.
     * @param[in] cx [double] Physical x coordinate of the new region centre.
     * @param[in] cy [double] Physical y coordinate of the new region centre.
     * @param[in] radius [double] New region radius in physical units.
     * @param[in] label [const std::string&] New display label.
     */
    void updateMeta( int engine_idx, double cx, double cy, double radius, const std::string& label );

    /**
     * @brief Cache the latest vortices/charge of every track from the engine (locks display).
     * Skips the frame entirely when the solver holds the display lock; the next
     * frame samples a fuller series instead of blocking the GUI thread.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the analysis engine and display lock.
     */
    void sample( GuiContext& ctx );

    /**
     * @brief First enabled track bound to a matrix, or nullptr when none is.
     * @param[in] matrix_name [const std::string&] Declared matrix name.
     * @return [const TrackedTopology*] The matching track, or nullptr when none is enabled.
     */
    const TrackedTopology* forMatrix( const std::string& matrix_name ) const;
};

}

#endif
