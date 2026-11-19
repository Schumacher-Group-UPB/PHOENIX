#pragma once

#ifdef SFML_RENDER

/**
 * @file dock_layout.hpp
 * @brief Fullscreen dockspace host and panel tiling.
 */

#include <string>
#include <vector>
#include "imgui.h"

namespace PHOENIX::Gui {

/**
 * @brief Fullscreen dockspace host and panel tiling. The initial layout docks the
 * Control window to a left node (22%) and the first matrix view to the
 * right node; new panels auto-dock into the right node (default_dock_id).
 */
class DockLayout {
   public:
    ImGuiID default_dock_id = 0; ///< dock node new panels auto-dock into.

    /**
     * @brief Render the transparent fullscreen dockspace host window. On the first
     * call (with no restored imgui.ini layout) the default split is created
     * and first_panel_title is docked to the right.
     * The default split is built only when the restored layout has no node or a bare
     * leaf, so an imgui.ini written by the user is left alone.
     * @param[in] first_panel_title [const char*] Window title docked to the right node on the first call.
     */
    void renderDockspaceHost( const char* first_panel_title );

    /**
     * @brief Re-tile all given panel titles into a balanced split of the right node.
     * The rebuild invalidates the previous node id, so default_dock_id is refreshed
     * from the new tree before anything is docked, keeping later panels in place.
     * @param[in] open_titles [const std::vector<std::string>&] Titles of the panels to re-tile; duplicates are not filtered.
     */
    void tileViews( const std::vector<std::string>& open_titles );

   private:
    bool layout_initialized_ = false; ///< whether the default split has been created.
};

}

#endif
