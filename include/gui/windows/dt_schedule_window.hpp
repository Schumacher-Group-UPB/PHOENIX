#pragma once

/**
 * @file dt_schedule_window.hpp
 * @brief "dt Schedule" window: interactive timeline editor for the pseudo-adaptive
 *        timestep schedule (trigger time ps -> dt ps).
 */

#ifdef SFML_RENDER

#include <utility>
#include <vector>
#include "core/types.hpp"

namespace PHOENIX {
class SystemParameters;
}

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Owns the interactive dt-schedule editor: a piecewise-constant timestep, where
 * each trigger time (ps) switches the solver to the paired dt (ps).
 *
 * Draws the schedule as a staircase with draggable handles plus a synchronized row
 * table, and commits through the same registry descriptor / apply path as the
 * Parameters window (registry key `--dt-adaptive`).
 * @note The solver cursor into the schedule is monotonic, so triggers already behind
 * the current simulation time cannot take effect this run. They are drawn greyed
 * rather than hidden, with a shaded band left of the current time.
 */
class DtScheduleWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the action bar, the schedule plot and the trigger table.
     * The buffer is reseeded on every fresh open, since the live value can change
     * while the window is closed (config load, Revert to Default). The plot rebinds
     * ImPlot's click-to-fit to middle-double-click so left-double-click can add a
     * point, and restores the binding unconditionally after the plot. Triggers left
     * of the cursor are shown greyed: the solver's cursor is monotonic, so they
     * cannot take effect this run.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    /**
     * @brief Pair of trigger time and timestep.
     */
    using Entry = std::pair<Type::real, Type::real>; ///< (trigger ps, dt ps)

    std::vector<Entry> edit_; ///< edit buffer (kept sorted on commit)
    bool synced_   = false;   ///< whether edit_ was seeded from the system
    bool was_open_ = false;   ///< last frame's open state (reload on reopen)
    bool fit_next_ = false;   ///< reset the plot axes on the next frame
    int  selected_ = -1;      ///< index of the selected point, or -1

    double ctx_x_        = 0.0; ///< context-menu anchor time (ps)
    double ctx_y_        = 0.0; ///< context-menu anchor dt (ps)
    int    ctx_hover_pt_ = -1;  ///< point under the cursor when the popup opened, or -1

    /**
     * @brief (Re)seed edit_ from the live schedule and sort it.
     * @param[in,out] sys [SystemParameters&] Parameters whose live schedule seeds the buffer.
     */
    void loadFromSystem( SystemParameters& sys );

    /**
     * @brief Sort edit_ by (trigger, dt) and commit it through the registry.
     * Uses the Parameters window's apply path: the registry setter under a solver
     * pause (a no-op when no solver runs), a debounced dirty marker so a drag does
     * not recompile per frame, then one timeline event.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the parameters and solver control.
     */
    void commit( GuiContext& ctx );
};

}

#endif
