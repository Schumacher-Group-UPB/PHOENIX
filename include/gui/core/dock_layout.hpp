#pragma once

#ifdef SFML_RENDER

/**
 * @file dock_layout.hpp
 * @brief The two dockspace hosts (sticky Properties column, editor area), the default editor layout and panel tiling.
 */

#include <string>
#include <vector>
#include "imgui.h"

#include "gui/core/layout_tokens.hpp"
#include "gui/core/workbench.hpp"

namespace PHOENIX::Gui {

/**
 * @brief The dockspace hosts, the default layout, panel tiling and the workbench set.
 *
 * The work area right of the rail is split into two dockspaces: a left column of one global,
 * resizable width (default 520 design px) that hosts the Properties window and is sticky across
 * workbenches, and the editor area that holds everything else: a centre node for matrix views
 * and a tabbed analysis dock to its right (42 %; the Analysis preset splits it into a Spectrum node above and the rest below). Every window is docked by title, so a window that is
 * opened later appears in its slot instead of floating. New matrix panels auto-dock into the centre node (default_dock_id), which
 * is re-read from the dockspace's central node every frame, so it is also valid for a layout
 * restored from imgui.ini. A restored layout is left alone; only a reset request replaces it.
 */
class DockLayout {
   public:
    WorkbenchSet workbenches; ///< Named editor arrangements switched from the top bar.
    float        props_width = Layout::kPropsW; ///< Width of the Properties column in design px; changed by its splitter and persisted in layouts.
    ImGuiID default_dock_id = 0; ///< dock node new matrix panels auto-dock into: the central node of the dockspace, 0 before the first frame.

    /**
     * @brief Renders the Properties column host, its splitter and the editor-area host, and applies the default layout when due.
     * The Properties dockspace is created once (when absent from the restored ini) and never rebuilt by a reset;
     * only the editor dockspace is rebuilt.
     * The default tree is built on the first call when the restored layout has no node or a bare
     * leaf, and on a reset request. A rebuild invalidates the previous node ids, so default_dock_id
     * is refreshed first and the panels are tiled into the new centre node. Without a rebuild,
     * default_dock_id follows the central node of the restored tree.
     * Windows queued by dockWhenReady() are docked into the centre node afterwards, also after a rebuild.
     * @param[in] panel_titles [const std::vector<std::string>&] Titles of the open matrix panels, re-docked after a rebuild.
     * @return [bool] true when the tree was rebuilt this frame, so callers must refresh node ids they cached.
     */
    bool renderDockspaceHost( const std::vector<std::string>& panel_titles );

    /**
     * @brief Re-tiles all given panel titles into a balanced split of the centre node.
     * The rebuild invalidates the previous node id, so default_dock_id is refreshed
     * from the new tree before anything is docked, keeping later panels in place.
     * @param[in] open_titles [const std::vector<std::string>&] Titles of the panels to re-tile; duplicates are not filtered.
     */
    void tileViews( const std::vector<std::string>& open_titles );

    /**
     * @brief Dock node a dynamic window (matrix view, envelope editor) should request when it appears.
     * A panel created before the first frame has no node yet (saved_dock_id is 0); it goes to the
     * centre node unless the restored `imgui.ini` already docks a window of that title.
     * @param[in] saved_dock_id [ImGuiID] Last known node of the window, or 0.
     * @param[in] title [const char*] Window title including its `###` id.
     * @return [ImGuiID] Node to pass to SetNextWindowDockID(), or 0 to leave the restored placement alone.
     */
    ImGuiID targetFor( ImGuiID saved_dock_id, const char* title ) const;

    /**
     * @brief Requests the default layout; applied by the next renderDockspaceHost().
     */
    void resetToDefault();

    /**
     * @brief Queues a window to be docked into the centre node by the next renderDockspaceHost().
     * Used for an editor moved into a workbench, whose stored arrangement has no place for it. A rebuild of the
     * default tree docks it into the analysis dock, so the entry is applied after a rebuild too and the window ends in the centre node.
     * @param[in] title [std::string] ImGui id of the window.
     */
    void dockWhenReady( std::string title );

   private:
    bool layout_initialized_ = false; ///< whether the first-frame layout decision was made.
    bool reset_pending_      = false; ///< a reset to the default layout was requested.
    std::vector<std::string> dock_when_ready_; ///< Windows to dock into the centre node at the next renderDockspaceHost().
};

}

#endif
