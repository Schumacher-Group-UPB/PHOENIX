/**
 * @file dock_layout.cpp
 * @brief The default dockspace tree and the tiling of open panels into it.
 */

#ifdef SFML_RENDER

#include "gui/core/dock_layout.hpp"

#include <algorithm>
#include <initializer_list>

#include "imgui_internal.h"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/workbench.hpp"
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
 * @brief Index of the active workbench's built-in preset.
 * @param[in] set [const WorkbenchSet&] Workbench set to read.
 * @return [int] 0 Setup, 1 Run, 2 Analysis, anything else for user-made workbenches.
 */
int activePreset( const WorkbenchSet& set ) {
    return set.items()[(size_t)set.active()].preset;
}

/**
 * @brief Rebuilds the editor dockspace node tree and returns the node matrix views dock into.
 * The area gives 58 % to the centre node and 42 % to a tabbed dock on its right that every analysis,
 * data and tool window docks into. The Analysis preset (2) splits that dock in half: the Spectrum
 * window on top, everything else below. The tree is destroyed first, so the caller must discard any
 * node id it held. Windows are docked by title, which also covers windows that are closed now and
 * opened later.
 * @param[in] size [ImVec2] Size of the editor area in pixels.
 * @param[in] preset [int] Preset of the workbench the tree is built for.
 * @return [ImGuiID] Id of the centre dock node that matrix views dock into.
 */
ImGuiID createDefaultDockspace( ImVec2 size, int preset ) {
    ImGuiID dock_id = ImGui::GetID( "PhoenixDock" );
    ImGui::DockBuilderRemoveNode( dock_id );
    ImGui::DockBuilderAddNode( dock_id, ImGuiDockNodeFlags_DockSpace );
    ImGui::DockBuilderSetNodeSize( dock_id, size );

    ImGuiID analysis_id, center_id;
    ImGui::DockBuilderSplitNode( dock_id, ImGuiDir_Right, 0.42f, &analysis_id, &center_id );
    ImGuiID spectrum_id = 0;
    if ( preset == 2 )
        ImGui::DockBuilderSplitNode( analysis_id, ImGuiDir_Up, 0.5f, &spectrum_id, &analysis_id );

    dockAll( analysis_id,
             { kTimeEvolutionWindowId, kTimeEvolutionFftWindowId, "Kymograph##kymo", kTopologyWindowId,
               kObservablesWindowId, kModeWindowId, "Overview##ovw", "Parameters###params", "Run Summary##runsum",
               "Timeline##timeline", "History Matrix##histmat", "Snapshot Compare##snapcmp", "Snapshot Preview##snapprev",
               "Δt Schedule##dtsched", "Runstring##rswin", "Benchmarking##bench" } );
    if ( spectrum_id != 0 )
        dockAll( spectrum_id, { kTimeEvolutionFftWindowId } );
    ImGui::DockBuilderFinish( dock_id );
    return center_id;
}

/**
 * @brief Creates the dockspace of the Properties column holding the Properties window, unless the restored ini already has it.
 * An ini without this dockspace is a fresh start or a layout that predates the Properties column; the
 * caller rebuilds the editor tree then, because the old tree docks windows into nodes that no longer exist.
 * @param[in] size [ImVec2] Size of the column in pixels.
 * @return [bool] true when the dockspace had to be created.
 */
bool ensurePropsDockspace( ImVec2 size ) {
    const ImGuiID dock_id = ImGui::GetID( "PropsDock" );
    ImGuiDockNode* node   = ImGui::DockBuilderGetNode( dock_id );
    if ( node && !node->IsLeafNode() ) return false;
    if ( node && !node->Windows.empty() ) return false;
    ImGui::DockBuilderRemoveNode( dock_id );
    ImGui::DockBuilderAddNode( dock_id, ImGuiDockNodeFlags_DockSpace | ImGuiDockNodeFlags_NoTabBar );
    ImGui::DockBuilderSetNodeSize( dock_id, size );
    ImGui::DockBuilderDockWindow( kPropertiesWindowId, dock_id );
    ImGui::DockBuilderFinish( dock_id );
    return true;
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
    constexpr ImGuiWindowFlags kHostFlags =
        ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus | ImGuiWindowFlags_NoBackground |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar;

    const float split_w = Layout::px( 6.f );
    const float max_w   = std::max( Layout::px( 300.f ), vp->WorkSize.x * 0.6f );
    const float props_w = std::clamp( Layout::px( props_width ), Layout::px( 300.f ), max_w );
    const ImVec2 editor_pos( vp->WorkPos.x + props_w + split_w, vp->WorkPos.y );
    const ImVec2 editor_size( std::max( 1.f, vp->WorkSize.x - props_w - split_w ), vp->WorkSize.y );

    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( 0, 0 ) );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowRounding, 0.0f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowBorderSize, 0.0f );

    ImGui::SetNextWindowPos( vp->WorkPos );
    ImGui::SetNextWindowSize( ImVec2( props_w, vp->WorkSize.y ) );
    ImGui::SetNextWindowViewport( vp->ID );
    ImGui::Begin( kPropsHostWindow, nullptr, kHostFlags );
    const bool props_created = ensurePropsDockspace( ImVec2( props_w, vp->WorkSize.y ) );
    ImGui::DockSpace( ImGui::GetID( "PropsDock" ), ImVec2( 0, 0 ), ImGuiDockNodeFlags_NoTabBar );
    ImGui::End();

    ImGui::SetNextWindowPos( ImVec2( vp->WorkPos.x + props_w, vp->WorkPos.y ) );
    ImGui::SetNextWindowSize( ImVec2( std::max( 1.f, split_w ), std::max( 1.f, vp->WorkSize.y ) ) );
    ImGui::SetNextWindowViewport( vp->ID );
    ImGui::Begin( "PropsSplit##host", nullptr, kHostFlags );
    ImGui::InvisibleButton( "##props_split", ImVec2( std::max( 1.f, split_w ), std::max( 1.f, vp->WorkSize.y ) ) );
    if ( ImGui::IsItemHovered() || ImGui::IsItemActive() ) ImGui::SetMouseCursor( ImGuiMouseCursor_ResizeEW );
    if ( ImGui::IsItemActive() ) {
        const float w = std::clamp( props_w + ImGui::GetIO().MouseDelta.x, Layout::px( 300.f ), max_w );
        props_width   = w / Layout::px( 1.f );
    }
    ImGui::End();

    ImGui::SetNextWindowPos( editor_pos );
    ImGui::SetNextWindowSize( editor_size );
    ImGui::SetNextWindowViewport( vp->ID );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( Layout::px( 8.f ), Layout::px( 8.f ) ) );
    ImGui::Begin( "DockSpace##host", nullptr, kHostFlags );
    ImGui::PopStyleVar( 4 );
    ImGuiID dock_id = ImGui::GetID( "PhoenixDock" );
    ImGui::DockSpace( dock_id, ImVec2( 0, 0 ), ImGuiDockNodeFlags_PassthruCentralNode );

    bool rebuild = reset_pending_ || props_created;
    if ( !layout_initialized_ ) {
        layout_initialized_ = true;
        ImGuiDockNode* node = ImGui::DockBuilderGetNode( dock_id );
        rebuild = rebuild || node == nullptr || node->IsLeafNode();
    }
    reset_pending_ = false;

    if ( rebuild ) {
        std::vector<std::string> titles = panel_titles;
        default_dock_id = createDefaultDockspace( editor_size, activePreset( workbenches ) );
        if ( !titles.empty() )
            tileHelper( default_dock_id, titles, 0, (int)titles.size(), true );
    } else if ( const ImGuiDockNode* central = ImGui::DockBuilderGetCentralNode( dock_id ) ) {
        default_dock_id = central->ID;
    }
    if ( default_dock_id != 0 )
        for ( const std::string& title : dock_when_ready_ ) ImGui::DockBuilderDockWindow( title.c_str(), default_dock_id );
    dock_when_ready_.clear();
    ImGui::End();
    return rebuild;
}

ImGuiID DockLayout::targetFor( ImGuiID saved_dock_id, const char* title ) const {
    if ( saved_dock_id != 0 ) return saved_dock_id;
    const ImGuiWindowSettings* settings = ImGui::FindWindowSettingsByID( ImHashStr( title ) );
    return settings && settings->DockId != 0 ? 0 : default_dock_id;
}

void DockLayout::resetToDefault() { reset_pending_ = true; }

void DockLayout::dockWhenReady( std::string title ) { dock_when_ready_.push_back( std::move( title ) ); }

void DockLayout::tileViews( const std::vector<std::string>& open_titles ) {
    if ( open_titles.empty() ) return;
    std::vector<std::string> titles = open_titles;

    default_dock_id = createDefaultDockspace( ImGui::GetMainViewport()->WorkSize, activePreset( workbenches ) );

    tileHelper( default_dock_id, titles, 0, (int)titles.size(), true );
}

}

#endif
