#pragma once

/**
 * @file history_matrix_window.hpp
 * @brief "History Matrix" panel: Record and Browse tabs for history matrices.
 */

#ifdef SFML_RENDER

#include "imgui.h"
#include "gui/core/window_frame.hpp"
#include "gui/windows/history_viewer_window.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "History Matrix" panel: the tabbed container for the history feature.
 *
 * Its two tabs are Record (enable, region, subsample, time window) and Browse (the frame
 * browser).
 * @note The ImGui window id stays exactly "History Matrix##histmat": renaming it would
 * break users' imgui.ini dock layouts.
 */
class HistoryMatrixWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the container window and its two tabs.
     * The ImGui id stays "History Matrix##histmat" because users' imgui.ini dock
     * layouts reference it; renaming it would drop their saved docking.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

    /**
     * @brief The window's tabs (label + body). Single source for rendering and
     *        for the screenshot candidate list.
     * Opening Browse rescans the output directory, so frames recorded since the last
     * visit appear without pressing "Browse recorded frames" on the Record tab.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @return [std::vector<TabPage>] Tab pages in display order.
     */
    std::vector<TabPage> tabs( GuiContext& ctx );

   private:
    /**
     * @brief Draws the enable toggle, region, subsample and time-gate editors.
     * Live edits run under ScopedSolverPause and then mark the parameters dirty, so
     * the next step picks the new region up; Setup-context edits skip both because
     * no run is in flight. The write cadence is not here: it is the `history` output
     * channel, edited in the Control window.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRecordTab( GuiContext& ctx );

    /**
     * @brief Draws one history parameter as a table row: name, editor, unit.
     * The unit is taken from the bracket suffix of the descriptor's display name.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] key [const char*] CLI key of the parameter, for example "--historyStartX".
     * @return [bool] False when the parameter does not exist or is not editable in the current mode.
     */
    bool renderParameterRow( GuiContext& ctx, const char* key );

    /**
     * @brief Draws the recording status: off, waiting for the time window, or recording with a spinner.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the system.
     */
    void renderRecordingState( GuiContext& ctx );

    HistoryViewerWindow viewer_; ///< Browse tab body (owns its own index/load state)

    bool request_browse_ = false; ///< One-shot request from the Record tab's "Browse recorded frames" button to switch to the Browse tab; passed to tabBar() as its force index.

    float spinner_nextdot_ = 0.f; ///< Animation phase for the ImSpinner active-history indicator; advanced each frame while drawing so the thickness wave travels.
};

}

#endif
