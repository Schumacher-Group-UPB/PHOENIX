#pragma once

/**
 * @file timeline_window.hpp
 * @brief "Timeline" window: record, view, edit and export the parameter-change events.
 */

#ifdef SFML_RENDER

#include <string>
#include <vector>

namespace PHOENIX {
struct TimelineEvent;
class ChangeTimeline;
}

namespace PHOENIX::Gui {

struct GuiContext;
class TimelineRecorder;

/**
 * @brief "Timeline" window.
 */
class TimelineWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the toolbar, the event strip, the event table and the edit card.
     * Events are plotted at their raw `sim_time` while the replay head sits at
     * `t_now + time_offset`, so the head aligns with the frame the table shows. The
     * strip rebinds ImPlot's click-to-fit to middle-double-click to free the
     * left-double-click for selection, and restores the binding after the plot. A
     * drag writes the new time under a solver pause but sorts only on release, so
     * the drag id stays stable; the edit card therefore works on a copy, which the
     * following resort cannot invalidate. An import also sets `timeline_filepath`
     * so replay stays enabled exactly as with `--timeline` on the command line.
     * With no events the strip and table give way to an empty state that names the next action.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    char export_path_buf_[512] = {}; ///< export path edit buffer
    int  selected_event_       = -1; ///< index of the selected event, or -1
    int  dragging_event_       = -1; ///< Event being horizontally dragged in the timeline strip, or -1.
    bool fit_next_             = false; ///< Re-fit the strip axes on the next frame (Reset view).
    bool scroll_to_selected_   = false; ///< One-shot: scroll the event table to the selected row.

    /**
     * @brief Draws the toolbar (record, import, export, replay and view resets, clear) and the status line.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the recorder and solver control.
     */
    void renderToolbar( GuiContext& ctx );

    /**
     * @brief Draws the export and export-failed modals.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the recorder and the run metadata written with the file.
     */
    void renderExportPopups( GuiContext& ctx );

    /**
     * @brief Draws the lane strip with the replay head, its drag handles, hover tooltip and context menu, then the lane legend.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the recorder, clock and solver control.
     */
    void renderStrip( GuiContext& ctx );

    /**
     * @brief Draws the event table with stretch columns, so no key or value is cut off at any window width.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the recorder and the registry units.
     * @param[in] height [float] Table height in pixels.
     */
    void renderEventTable( GuiContext& ctx, float height );

    /**
     * @brief Draws the edit card of the selected event: time, key, value, apply now and delete.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the recorder and solver control.
     */
    void renderEditCard( GuiContext& ctx );

    /**
     * @brief Re-sorts the timeline and re-finds @p moved so the selection follows it.
     * @param[in,out] timeline [PHOENIX::ChangeTimeline&] Timeline to sort.
     * @param[in] moved [const PHOENIX::TimelineEvent&] Copy of the event to find again; -1 is selected when it is gone.
     */
    void resortKeepingSelection( PHOENIX::ChangeTimeline& timeline, const PHOENIX::TimelineEvent& moved );
};

}

#endif
