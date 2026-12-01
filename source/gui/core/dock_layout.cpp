/**
 * @file dock_layout.cpp
 * @brief The default dockspace tree and the tiling of open panels into it.
 */

#ifdef SFML_RENDER

#include "gui/core/dock_layout.hpp"

#include <initializer_list>

#include "imgui_internal.h"
#include "gui/windows/mode_window.hpp"
#include "gui/windows/observables_window.hpp"
#include "gui/windows/topology_window.hpp"
#include "gui/windows/tracked_points.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Docks every listed window into @p node, in order, so the first one is the tab shown first.
 * @param[in] node [ImGuiID] Dock node that receives the windows.
 * @param[in] titles [std::initializer_list<const char*>] Window titles exactly as passed to ImGui::Begin; windows that are closed or do not exist yet are docked on first appearance.
 */
void dockAll( ImGuiID node, std::initializer_list<const char*> titles ) {
    for ( const char* t : titles )
        ImGui::DockBuilderDockWindow( t, node );
}

/**
 * @brief Rebuilds the dockspace node tree and returns the node matrix views dock into.
 * The left column (28 %) stacks Control (62 %, its processing table is tall) above a tabbed hub
 * (Overview, Snapshots, Parameters).
 * The right area gives 64 % to the centre node and 36 % to a tabbed analysis dock that every
 * analysis, data and tool window docks into. Setup is docked into the centre node: Control and
 * Setup are mode-exclusive, so the centre holds the launch form before a run and the matrix
 * views during it, and one tree serves both modes. The tree is destroyed first, so the caller
 * must discard any node id it held. Windows are docked by title, which also covers windows that
 * are closed now and opened later.
 * @return [ImGuiID] Id of the centre dock node that matrix views dock into.
 */
ImGuiID createDefaultDockspace() {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGuiID dock_id   = ImGui::GetID( "PhoenixDock" );
    ImGui::DockBuilderRemoveNode( dock_id );
    ImGui::DockBuilderAddNode( dock_id, ImGuiDockNodeFlags_DockSpace );
    ImGui::DockBuilderSetNodeSize( dock_id, vp->Size );

    ImGuiID left_id, rest_id;
    ImGui::DockBuilderSplitNode( dock_id, ImGuiDir_Left, 0.28f, &left_id, &rest_id );
    ImGuiID control_id, hub_id;
    ImGui::DockBuilderSplitNode( left_id, ImGuiDir_Up, 0.62f, &control_id, &hub_id );
    ImGuiID analysis_id, center_id;
    ImGui::DockBuilderSplitNode( rest_id, ImGuiDir_Down, 0.36f, &analysis_id, &center_id );

    dockAll( control_id, { "Control##ctrl" } );
    dockAll( center_id, { "Setup##setup" } );
    dockAll( hub_id, { "Overview##ovw", "Snapshots##snap", "Parameters###params" } );
    dockAll( analysis_id,
             { kTimeEvolutionWindowId, kTimeEvolutionFftWindowId, "Kymograph##kymo", kTopologyWindowId,
               kObservablesWindowId, kModeWindowId, "Run Summary##runsum", "Timeline##timeline",
               "History Matrix##histmat", "Snapshot Compare##snapcmp", "Snapshot Preview##snapprev",
               "\xCE\x94t Schedule##dtsched", "Runstring##rswin", "Benchmarking##bench", "Developer##dev" } );
    ImGui::DockBuilderFinish( dock_id );
    return center_id;
}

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

bool DockLayout::renderDockspaceHost( const std::vector<std::string>& panel_titles ) {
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

    bool rebuild = reset_pending_;
    if ( !layout_initialized_ ) {
        layout_initialized_ = true;
        ImGuiDockNode* node = ImGui::DockBuilderGetNode( dock_id );
        rebuild = rebuild || node == nullptr || node->IsLeafNode();
    }
    reset_pending_ = false;

    if ( rebuild ) {
        std::vector<std::string> titles = panel_titles;
        default_dock_id = createDefaultDockspace();
        if ( !titles.empty() )
            tileHelper( default_dock_id, titles, 0, (int)titles.size(), true );
    } else if ( const ImGuiDockNode* central = ImGui::DockBuilderGetCentralNode( dock_id ) ) {
        default_dock_id = central->ID;
    }
    ImGui::End();
    return rebuild;
}

ImGuiID DockLayout::targetFor( ImGuiID saved_dock_id, const char* title ) const {
    if ( saved_dock_id != 0 ) return saved_dock_id;
    const ImGuiWindowSettings* settings = ImGui::FindWindowSettingsByID( ImHashStr( title ) );
    return settings && settings->DockId != 0 ? 0 : default_dock_id;
}

void DockLayout::resetToDefault() { reset_pending_ = true; }

void DockLayout::tileViews( const std::vector<std::string>& open_titles ) {
    if ( open_titles.empty() ) return;
    std::vector<std::string> titles = open_titles;

    default_dock_id = createDefaultDockspace();

    tileHelper( default_dock_id, titles, 0, (int)titles.size(), true );
}

}

#endif
