#ifdef SFML_RENDER

#include "gui/windows/menu_bar.hpp"

#include "imgui.h"
#include "solver/solver.hpp"
#include "backend/backend.hpp"
#include "gui/core/dock_layout.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/popout_manager.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

void MenuBar::render( GuiContext& ctx, const WindowTable& table ) {
    auto& w = ctx.windows;

    if ( ImGui::BeginMainMenuBar() ) {
        if ( ImGui::BeginMenu( "Views" ) ) {
            // The window-opening verbs that used to sit in the Control window's
            // "Views" section. They duplicated this menu, so the section is gone
            // and the verbs live here only. The keyboard shortcuts are unchanged
            // — they are raised in core/shortcuts.cu and executed by GuiApp, and
            // never went through the Control window at all.
            if ( ImGui::MenuItem( "New View", "N" ) )
                ctx.panels.add( ctx, 0 );
            if ( ImGui::MenuItem( "Tile Views", "T" ) )
                ctx.dock.tileViews( ctx.panels.openTitles() );
            ImGui::Separator();
            // Per-panel visibility, the list the Control window used to show.
            if ( ctx.panels.panels.empty() )
                ImGui::TextDisabled( "No views open" );
            for ( auto& p : ctx.panels.panels ) {
                bool vis = p.open;
                if ( ImGui::MenuItem( stripImGuiId( p.title ).c_str(), nullptr, &vis ) )
                    p.open = vis;
            }
            ImGui::EndMenu();
        }
        if ( ImGui::BeginMenu( "Windows" ) ) {
            // Bound-pointer toggle (checked state = window open).
            ImGui::MenuItem( "Parameters...", nullptr, &w.parameters.open );
            ImGui::MenuItem( "Overview",      nullptr, &w.overview.open );
            if ( ImGui::MenuItem( "Envelope Editor", "E" ) )
                ctx.env_editors.add( ctx );
            ImGui::MenuItem( "Snapshots",     nullptr, &w.snapshots.open );
            ImGui::MenuItem( "Time Evolution", nullptr, &w.tracked_points.open );
            ImGui::MenuItem( "Kymograph",      nullptr, &w.tracked_cuts.open );
            ImGui::MenuItem( "Benchmarking",   nullptr, &w.benchmark.open );
            // Leave the item enabled so the user can open the window and read
            // WHY live benchmarking is unavailable on the active backend.
            {
                const PHOENIX::BackendCapabilities* caps =
                    PHOENIX::BackendRegistry::find( ctx.system().backend );
                if ( caps && !caps->supports_live_instrumentation )
                    attachTooltip( "Live benchmarking requires the CUDA backend" );
            }
            ImGui::MenuItem( "Developer",      nullptr, &w.developer.open );
            ImGui::MenuItem( "Timeline",       nullptr, &w.timeline.open );
            // History is one tabbed panel now (Record + Browse, subplan 06);
            // the separate "History Viewer" entry is gone.
            ImGui::MenuItem( "History",        nullptr, &w.history_matrix.open );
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
            ImGui::EndMenu();
        }
        if ( ImGui::BeginMenu( "Project" ) ) {
            if ( ImGui::MenuItem( "Save Project..." ) ) w.projects.openSaveProject();
            if ( ImGui::MenuItem( "Load Project..." ) ) {
                // Folds into the Setup window's Project tab: if a run is live it
                // is stopped first (the same frame-boundary request), then the
                // Setup opens on the Project tab ready to import.
                ctx.goto_setup_project_tab = true;
                if ( ctx.mode == AppMode::Running ) ctx.pending_stop = true;
            }
            ImGui::Separator();
            // Shareable config-only .txt export (the classic quick save).
            if ( ImGui::MenuItem( "Save Config as .txt..." ) ) w.projects.openSaveConfig();
            ImGui::Separator();
            if ( ImGui::MenuItem( "View Runstring", nullptr, w.runstring.open ) ) {
                w.runstring.open = !w.runstring.open;
                if ( w.runstring.open )
                    w.runstring.refresh( ctx.system() );
            }
            ImGui::EndMenu();
        }
        if ( ImGui::BeginMenu( "Layout" ) ) {
            // The WORKSPACE root, not this run's output folder: a layout
            // describes the workspace, and each launch's run_NNN/ is a fresh
            // directory that would never contain the default layout.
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
            ImGui::EndMenu();
        }
        ImGui::EndMainMenuBar();
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
