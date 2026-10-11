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
} // namespace PHOENIX

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Owns the interactive dt-schedule editor.
 *
 * The schedule is a piecewise-constant timestep: at each trigger time (ps) the
 * solver switches to the paired dt (ps). This window draws it as a staircase on
 * a time axis with draggable handles, plus a synchronized row table, and commits
 * through the same registry descriptor / apply path as the Parameters window
 * (`--dt-adaptive`).
 *
 * The solver cursor into the schedule is monotonic, so triggers already behind
 * the current simulation time cannot take effect this run; they are drawn greyed
 * rather than hidden, and the shaded band left of the current time makes that
 * bound visible.
 */
class DtScheduleWindow {
   public:
    bool open = false; ///< whether the window is open

    /** @brief Render the dt Schedule window body. */
    void render( GuiContext& ctx );

   private:
    using Entry = std::pair<Type::real, Type::real>; ///< (trigger ps, dt ps)

    std::vector<Entry> edit_; ///< edit buffer (kept sorted on commit)
    bool synced_   = false;   ///< whether edit_ was seeded from the system
    bool was_open_ = false;   ///< last frame's open state (reload on reopen)
    bool fit_next_ = false;   ///< reset the plot axes on the next frame
    int  selected_ = -1;      ///< index of the selected point, or -1

    // Context-menu state (persists across frames while the popup is open).
    double ctx_x_        = 0.0; ///< popup anchor time (ps)
    double ctx_y_        = 0.0; ///< popup anchor dt (ps)
    int    ctx_hover_pt_ = -1;  ///< point under the cursor at popup time, or -1

    /** @brief (Re)seed edit_ from the live schedule and sort it. */
    void loadFromSystem( SystemParameters& sys );

    /** @brief Sort edit_ by (trigger, dt) and commit it through the registry. */
    void commit( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
