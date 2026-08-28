#ifdef SFML_RENDER

#include "gui/core/dock_layout.hpp"

#include "imgui_internal.h"

namespace PHOENIX::Gui {

namespace {
// Rebuild the full dockspace node tree: a 22% left column (run control on top,
// snapshots/recording/output tabbed below) and a right node for panels.
// Returns the right node id. This is the
// single place that creates the split, shared by the first-frame host setup
// and by tiling (tileViews destroys and recreates the tree, so the caller
// must refresh default_dock_id from the returned id).
ImGuiID createDefaultDockspace() {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGuiID dock_id   = ImGui::GetID( "PhoenixDock" );
    ImGui::DockBuilderRemoveNode( dock_id );
    ImGui::DockBuilderAddNode( dock_id, ImGuiDockNodeFlags_DockSpace );
    ImGui::DockBuilderSetNodeSize( dock_id, vp->Size );
    ImGuiID left_id, right_id;
    ImGui::DockBuilderSplitNode( dock_id, ImGuiDir_Left, 0.22f, &left_id, &right_id );
    // Split the left column: run control on top, the three windows that were
    // carved out of it (snapshots, recording, output) tabbed underneath. They
    // have no entry in layouts saved before the split, so this is the only place
    // that gives them a sane first-run home; each also carries a first-use
    // size/position for the case where an older imgui.ini keeps this branch from
    // running at all.
    ImGuiID left_top_id, left_bottom_id;
    ImGui::DockBuilderSplitNode( left_id, ImGuiDir_Up, 0.5f, &left_top_id, &left_bottom_id );
    // Control and Setup are mode-exclusive — buildWindowTable() submits exactly
    // one of them per frame — so docking both into the same node gives the left
    // column whichever one is live, with no tab bar in either mode.
    ImGui::DockBuilderDockWindow( "Control##ctrl", left_top_id );
    ImGui::DockBuilderDockWindow( "Setup##setup", left_top_id );
    ImGui::DockBuilderDockWindow( "Snapshots##snap", left_bottom_id );
    ImGui::DockBuilderDockWindow( "Recording##rec", left_bottom_id );
    ImGui::DockBuilderDockWindow( "Output##out", left_bottom_id );
    ImGui::DockBuilderFinish( dock_id );
    return right_id;
}
} // namespace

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
} // namespace

void DockLayout::tileViews( const std::vector<std::string>& open_titles ) {
    if ( open_titles.empty() ) return;
    std::vector<std::string> titles = open_titles;

    // The tree is destroyed and recreated here, so the previous
    // default_dock_id node id is stale — refresh it from the new tree so
    // panels added after tiling still auto-dock into the right node.
    default_dock_id = createDefaultDockspace();

    tileHelper( default_dock_id, titles, 0, (int)titles.size(), true );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
