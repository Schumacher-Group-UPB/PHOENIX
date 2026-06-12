#ifdef SFML_RENDER

#include "source/gui/sfml/core/dock_layout.hpp"

#include "imgui_internal.h"

namespace PHOENIX::Gui {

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
            ImGui::DockBuilderRemoveNode( dock_id );
            ImGui::DockBuilderAddNode( dock_id, ImGuiDockNodeFlags_DockSpace );
            ImGui::DockBuilderSetNodeSize( dock_id, vp->Size );
            ImGuiID left_id, right_id;
            ImGui::DockBuilderSplitNode( dock_id, ImGuiDir_Left, 0.22f, &left_id, &right_id );
            ImGui::DockBuilderDockWindow( "Control##ctrl",   left_id );
            ImGui::DockBuilderDockWindow( first_panel_title, right_id );
            ImGui::DockBuilderFinish( dock_id );
            default_dock_id = right_id;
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

    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGuiID dock_id   = ImGui::GetID( "PhoenixDock" );

    ImGui::DockBuilderRemoveNode( dock_id );
    ImGui::DockBuilderAddNode( dock_id, ImGuiDockNodeFlags_DockSpace );
    ImGui::DockBuilderSetNodeSize( dock_id, vp->Size );

    ImGuiID left_id, right_id;
    ImGui::DockBuilderSplitNode( dock_id, ImGuiDir_Left, 0.22f, &left_id, &right_id );
    ImGui::DockBuilderDockWindow( "Control##ctrl", left_id );

    tileHelper( right_id, titles, 0, (int)titles.size(), true );
    ImGui::DockBuilderFinish( dock_id );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
