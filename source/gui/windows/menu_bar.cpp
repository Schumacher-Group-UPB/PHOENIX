/**
 * @file menu_bar.cpp
 * @brief Main menu bar: run, view, analysis, data, project and help menus plus the run-state readout.
 */

#ifdef SFML_RENDER

#include "gui/windows/menu_bar.hpp"

#include <string>

#include "imgui.h"
#include "solver/solver.hpp"
#include "backend/backend.hpp"
#include "gui/core/dock_layout.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/popout_manager.hpp"
#include "gui/core/shortcuts.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Menu item whose accelerator column shows the key of a global shortcut.
 * @param[in] label [const char*] Item text.
 * @param[in] action [ShortcutAction] Shortcut whose key label is shown.
 * @param[in] enabled [bool] false to grey the item out.
 * @return [bool] true when the item was clicked.
 */
bool shortcutItem( const char* label, ShortcutAction action, bool enabled = true ) {
    return ImGui::MenuItem( label, shortcutLabel( action ), false, enabled );
}

/**
 * @brief The Run menu: pause/resume, stop and snapshot of the live run, plus run-level windows.
 * Items that act on a live solver are disabled in Setup mode.
 * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
 */
void runMenu( GuiContext& ctx ) {
    auto&      w    = ctx.windows;
    const bool live = ctx.hasSolver();
    if ( !ImGui::BeginMenu( "Run" ) ) return;
    if ( shortcutItem( ctx.solver_ctl.paused() ? "Resume" : "Pause", ShortcutAction::PauseResume, live ) )
        ctx.solver_ctl.togglePaused();
    if ( ImGui::MenuItem( "Stop Run", nullptr, false, live ) )
        ctx.pending_stop = true;
    if ( shortcutItem( "Take Snapshot", ShortcutAction::Snapshot, live ) )
        ctx.shortcuts.snapshot = true;
    ImGui::Separator();
    ImGui::MenuItem( "Parameters",   nullptr, &w.parameters.open );
    ImGui::MenuItem( "\xCE\x94t Schedule", nullptr, &w.dt_schedule.open );
    ImGui::MenuItem( "Timeline",     nullptr, &w.timeline.open );
    ImGui::MenuItem( "Run Summary",  nullptr, &w.run_summary.open );
    ImGui::EndMenu();
}

/**
 * @brief The Layout submenu of View: save, load, reset and pop-out of windows.
 * Layout work is recorded on the context as a pending request and applied at the frame
 * boundary, against the workspace root, because a run's own output directory never
 * contains the default layout.
 * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
 * @param[in] table [const WindowTable&] Windows offered by the "Pop out" submenu.
 */
void layoutMenu( GuiContext& ctx, const WindowTable& table ) {
    if ( ImGui::MenuItem( "Reset Layout" ) )
        ctx.dock.resetToDefault();
    ImGui::Separator();
    const std::string out_dir = ctx.system().filehandler.workspacePath;
    if ( ImGui::MenuItem( "Save Layout..." ) ) {
        const std::string p = pickLayoutSavePath( out_dir, "workspace.layout" );
        if ( !p.empty() ) ctx.pending_save_layout = p;
    }
    if ( ImGui::MenuItem( "Load Layout..." ) ) {
        const std::string p = pickLayoutOpenPath( out_dir );
        if ( !p.empty() ) ctx.pending_load_layout = p;
    }
    ImGui::Separator();
    if ( ImGui::MenuItem( "Save as Default" ) )
        ctx.pending_save_layout = out_dir + "default.layout";
    if ( ImGui::MenuItem( "Load Default" ) )
        ctx.pending_load_layout = out_dir + "default.layout";
    ImGui::Separator();
    if ( ImGui::BeginMenu( "Pop out" ) ) {
        for ( const auto& e : table ) {
            const bool out = ctx.popouts.isPoppedOut( e.id );
            if ( ImGui::MenuItem( e.label.c_str(), nullptr, out ) ) {
                if ( out )
                    ctx.popouts.requestDock( e.id );
                else
                    ctx.popouts.requestPopout( e.id, ImVec2( 80, 80 ), ImVec2( 900, 620 ) );
            }
        }
        ImGui::EndMenu();
    }
}

/**
 * @brief The View menu: matrix views, the hub window and the workspace layout.
 * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
 * @param[in] table [const WindowTable&] Windows offered by the layout menu's "Pop out" submenu.
 */
void viewMenu( GuiContext& ctx, const WindowTable& table ) {
    if ( !ImGui::BeginMenu( "View" ) ) return;
    if ( shortcutItem( "New View", ShortcutAction::NewView ) )
        ctx.panels.add( ctx, 0 );
    if ( shortcutItem( "Tile Views", ShortcutAction::TileViews ) )
        ctx.dock.tileViews( ctx.panels.openTitles() );
    ImGui::Separator();
    if ( ctx.panels.panels.empty() )
        ImGui::TextDisabled( "No views open" );
    for ( auto& p : ctx.panels.panels ) {
        bool vis = p.open;
        if ( ImGui::MenuItem( stripImGuiId( p.title ).c_str(), nullptr, &vis ) )
            p.open = vis;
    }
    ImGui::Separator();
    ImGui::MenuItem( "Overview", nullptr, &ctx.windows.overview.open );
    ImGui::Separator();
    if ( ImGui::BeginMenu( "Layout" ) ) {
        layoutMenu( ctx, table );
        ImGui::EndMenu();
    }
    ImGui::EndMenu();
}

/**
 * @brief The Analysis menu: tracker and projection windows, then the performance tools.
 * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
 */
void analysisMenu( GuiContext& ctx ) {
    auto& w = ctx.windows;
    if ( !ImGui::BeginMenu( "Analysis" ) ) return;
    ImGui::MenuItem( "Time Evolution", nullptr, &w.tracked_points.open );
    ImGui::MenuItem( "Kymograph",      nullptr, &w.tracked_cuts.open );
    ImGui::MenuItem( "Topology",       nullptr, &w.topology.open );
    ImGui::MenuItem( "Observables",    nullptr, &w.observables.open );
    ImGui::MenuItem( "Mode",           nullptr, &w.mode.open );
    ImGui::Separator();
    ImGui::MenuItem( "Benchmarking", nullptr, &w.benchmark.open );
    const PHOENIX::BackendCapabilities* caps = PHOENIX::BackendRegistry::find( ctx.system().backend );
    if ( caps && !caps->supports_live_instrumentation )
        attachTooltip( "Live benchmarking requires the CUDA backend" );
    ImGui::MenuItem( "Developer", nullptr, &w.developer.open );
    ImGui::EndMenu();
}

/**
 * @brief The Data menu: stored states and the envelope editor.
 * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
 */
void dataMenu( GuiContext& ctx ) {
    auto& w = ctx.windows;
    if ( !ImGui::BeginMenu( "Data" ) ) return;
    ImGui::MenuItem( "Snapshots",        nullptr, &w.snapshots.open );
    ImGui::MenuItem( "Snapshot Compare", nullptr, &w.snapshot_compare.open );
    ImGui::MenuItem( "History Matrix",   nullptr, &w.history_matrix.open );
    ImGui::Separator();
    if ( shortcutItem( "New Envelope Editor", ShortcutAction::EnvelopeEditor ) )
        ctx.env_editors.add( ctx );
    ImGui::EndMenu();
}

/**
 * @brief The Project menu: save and load projects, export the configuration, show the runstring.
 * "Load Project" folds into the Setup window's Project tab and stops a live run first.
 * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
 */
void projectMenu( GuiContext& ctx ) {
    auto& w = ctx.windows;
    if ( !ImGui::BeginMenu( "Project" ) ) return;
    if ( ImGui::MenuItem( "Save Project..." ) ) w.projects.openSaveProject();
    if ( ImGui::MenuItem( "Load Project..." ) ) {
        ctx.goto_setup_project_tab = true;
        if ( ctx.mode == AppMode::Running ) ctx.pending_stop = true;
    }
    ImGui::Separator();
    if ( ImGui::MenuItem( "Save Config as .txt..." ) ) w.projects.openSaveConfig();
    ImGui::Separator();
    if ( ImGui::MenuItem( "Runstring", nullptr, w.runstring.open ) ) {
        w.runstring.open = !w.runstring.open;
        if ( w.runstring.open ) {
            ctx.syncAnalysisSpecs();
            w.runstring.refresh( ctx.system() );
        }
    }
    ImGui::EndMenu();
}

/**
 * @brief The Help menu.
 * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
 */
void helpMenu( GuiContext& ctx ) {
    if ( !ImGui::BeginMenu( "Help" ) ) return;
    ImGui::MenuItem( "Keyboard Shortcuts", nullptr, &ctx.windows.shortcuts.open );
    ImGui::EndMenu();
}

/**
 * @brief Right-aligned run-state readout of the menu bar: state word and the simulation time.
 * Hidden when there is no room, so it never overlaps the menus.
 * @param[in] ctx [GuiContext&] GUI context supplying the run state and time.
 */
void runStateReadout( GuiContext& ctx ) {
    const RunState state = runState( ctx );
    std::string    text  = runStateLabel( state );
    if ( state != RunState::Idle )
        text += "   t = " + formatValue( ctx.frame.simulation_time, Unit::Kind::Time ) + " / " +
                formatValue( ctx.system().t_max, Unit::Kind::Time );
    const ImGuiStyle& st = ImGui::GetStyle();
    const float       w  = ImGui::CalcTextSize( text.c_str() ).x;
    const float       x  = ImGui::GetWindowWidth() - w - st.ItemSpacing.x * 2.f;
    if ( x <= ImGui::GetCursorPosX() + st.ItemSpacing.x * 2.f ) return;
    ImGui::SetCursorPosX( x );
    ImGui::PushStyleColor( ImGuiCol_Text, runStateColor( state ) );
    ImGui::TextUnformatted( text.c_str() );
    ImGui::PopStyleColor();
}

}

void MenuBar::render( GuiContext& ctx, const WindowTable& table ) {
    if ( !ImGui::BeginMainMenuBar() ) return;
    runMenu( ctx );
    viewMenu( ctx, table );
    analysisMenu( ctx );
    dataMenu( ctx );
    projectMenu( ctx );
    helpMenu( ctx );
    runStateReadout( ctx );
    ImGui::EndMainMenuBar();
}

}

#endif
