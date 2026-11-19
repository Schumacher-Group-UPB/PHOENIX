#pragma once

/**
 * @file timeline_window.hpp
 * @brief "Timeline" window: view and export the recorded parameter-change events.
 */

#ifdef SFML_RENDER

#include <string>
#include <vector>

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Timeline" window.
 */
class TimelineWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the recording bar, I/O modals, event strip and edit panel.
     * Events are plotted at their raw `sim_time` while the replay head sits at
     * `t_now + time_offset`, so the head aligns with the frame the table shows. The
     * strip rebinds ImPlot's click-to-fit to middle-double-click to free the
     * left-double-click for selection, and restores the binding after the plot. A
     * drag writes the new time under a solver pause but sorts only on release, so
     * the drag id stays stable; the edit panel therefore works on a copy, which the
     * following resort cannot invalidate. An import also sets `timeline_filepath`
     * so replay stays enabled exactly as with `--timeline` on the command line.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    char export_path_buf_[512] = {}; ///< export path edit buffer
    int  selected_event_       = -1; ///< index of the selected event, or -1
    int  dragging_event_       = -1; ///< Event being horizontally dragged in the timeline strip, or -1.
    bool fit_next_             = false; ///< Re-fit the strip axes on the next frame (Reset view).
    bool scroll_to_selected_   = false; ///< One-shot: scroll the event table to the selected row.
};

}

#endif
