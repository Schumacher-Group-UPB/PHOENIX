#pragma once

#ifdef SFML_RENDER

#include <string>
#include <vector>
#include "imgui.h"

namespace PHOENIX::Gui {

// Fullscreen dockspace host and panel tiling. The initial layout docks the
// Control window to a left node (22%) and the first matrix view to the
// right node; new panels auto-dock into the right node (default_dock_id).
class DockLayout {
   public:
    ImGuiID default_dock_id = 0;

    // Render the transparent fullscreen dockspace host window. On the first
    // call (with no restored imgui.ini layout) the default split is created
    // and first_panel_title is docked to the right.
    void renderDockspaceHost( const char* first_panel_title );

    // Re-tile all given panel titles into a balanced split of the right node.
    void tileViews( const std::vector<std::string>& open_titles );

   private:
    bool layout_initialized_ = false;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
