/**
 * @file dock_layout.cpp
 * @brief The default dockspace tree and the tiling of open panels into it.
 */

#ifdef SFML_RENDER

#include "gui/core/dock_layout.hpp"

#include "imgui_internal.h"

namespace PHOENIX::Gui {

namespace {
/**
 * @brief Rebuilds the dockspace node tree and returns the node panels dock into.
 * A 22% left column holds run control above the Snapshots window; Control and
 * Setup are mode-exclusive, so docking both into the same node gives the column
 * whichever is live without a tab bar. The Snapshots entry is the only place
 * that gives that window a first-run home, which also covers an imgui.ini saved
 * before it existed. The tree is destroyed first, so the caller must discard any
 * node id it held.
 * @return [ImGuiID] Id of the dock node (right of the left column) that panels dock into.
 */
ImGuiID createDefaultDockspace() {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGuiID dock_id   = ImGui::GetID( "PhoenixDock" );
    ImGui::DockBuilderRemoveNode( dock_id );
    ImGui::DockBuilderAddNode( dock_id, ImGuiDockNodeFlags_DockSpace );
    ImGui::DockBuilderSetNodeSize( dock_id, vp->Size );
    ImGuiID left_id, right_id;
    ImGui::DockBuilderSplitNode( dock_id, ImGuiDir_Left, 0.22f, &left_id, &right_id );
    ImGuiID left_top_id, left_bottom_id;
    ImGui::DockBuilderSplitNode( left_id, ImGuiDir_Up, 0.5f, &left_top_id, &left_bottom_id );
    ImGui::DockBuilderDockWindow( "Control##ctrl", left_top_id );
    ImGui::DockBuilderDockWindow( "Setup##setup", left_top_id );
    ImGui::DockBuilderDockWindow( "Snapshots##snap", left_bottom_id );
    ImGui::DockBuilderFinish( dock_id );
    return right_id;
}
}

void DockLayout::renderDockspaceHost( const char* first_panel_title ) {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos( vp->WorkPos );
    ImGui::SetNextWindowSize( vp->WorkSize );
    ImGui::SetNextWindowViewport( vp->ID );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding,    ImVec2( 0, 0 ) );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowRounding,   0.0f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowBorderSize, 0.0f );
    ImGui::Begin( "DockSpace##host", nullptr,
        ImGuiWindowFlags_NoDocking             |
        ImGuiWindowFlags_NoTitleBar            |
        ImGuiWindowFlags_NoResize              |
        ImGuiWindowFlags_NoMove                |
        ImGuiWindowFlags_NoBringToFrontOnFocus |
        ImGuiWindowFlags_NoNavFocus            |
        ImGuiWindowFlags_NoBackground );
    ImGui::PopStyleVar( 3 );
    ImGuiID dock_id = ImGui::GetID( "PhoenixDock" );
    ImGui::DockSpace( dock_id, ImVec2( 0, 0 ), ImGuiDockNodeFlags_PassthruCentralNode );

    if ( !layout_initialized_ ) {
        layout_initialized_ = true;
        ImGuiDockNode* node = ImGui::DockBuilderGetNode( dock_id );
        if ( node == nullptr || node->IsLeafNode() ) {
            default_dock_id = createDefaultDockspace();
            ImGui::DockBuilderDockWindow( first_panel_title, default_dock_id );
        }
    }

    ImGui::End();
}

namespace {
/**
 * @brief Splits @p node in half, alternating axes, until one title is left per leaf.
 * @param[in] node [ImGuiID] Dock node to subdivide.
 * @param[in,out] titles [std::vector<std::string>&] Window titles to dock; indexed by `start` and not modified.
 * @param[in] start [int] Index in `titles` of the first window assigned to this node.
 * @param[in] count [int] Number of windows assigned to this node.
 * @param[in] horiz [bool] true to split left/right at this level, false to split top/bottom.
 */
void tileHelper( ImGuiID node, std::vector<std::string>& titles,
                 int start, int count, bool horiz ) {
    if ( count == 1 ) {
        ImGui::DockBuilderDockWindow( titles[start].c_str(), node );
        return;
    }
    int a = count / 2, b = count - a;
    ImGuiID a_id, b_id;
    ImGui::DockBuilderSplitNode( node, horiz ? ImGuiDir_Left : ImGuiDir_Up,
                                  0.5f, &a_id, &b_id );
    tileHelper( a_id, titles, start,     a, !horiz );
    tileHelper( b_id, titles, start + a, b, !horiz );
}
}

void DockLayout::tileViews( const std::vector<std::string>& open_titles ) {
    if ( open_titles.empty() ) return;
    std::vector<std::string> titles = open_titles;

    default_dock_id = createDefaultDockspace();

    tileHelper( default_dock_id, titles, 0, (int)titles.size(), true );
}

}

#endif
