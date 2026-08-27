#ifdef SFML_RENDER

#include "gui/windows/menu_bar.hpp"

#include "imgui.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/popout_manager.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

void MenuBar::render( GuiContext& ctx, const WindowTable& table ) {
    auto& w = ctx.windows;

    if ( ImGui::BeginMainMenuBar() ) {
        if ( ImGui::BeginMenu( "Windows" ) ) {
            // Bound-pointer toggle (checked state = window open).
            ImGui::MenuItem( "Parameters...", nullptr, &w.parameters.open );
            ImGui::MenuItem( "Plots",          nullptr, &w.plots.open );
            ImGui::MenuItem( "Envelopes",      nullptr, &w.envelope_plots.open );
            ImGui::MenuItem( "Time Evolution", nullptr, &w.tracked_points.open );
            ImGui::MenuItem( "Kymograph",      nullptr, &w.tracked_cuts.open );
            ImGui::MenuItem( "Benchmarking",   nullptr, &w.benchmark.open );
            ImGui::MenuItem( "Developer",      nullptr, &w.developer.open );
            ImGui::MenuItem( "Timeline",       nullptr, &w.timeline.open );
            ImGui::MenuItem( "History Viewer", nullptr, &w.history_viewer.open );
            if ( ImGui::MenuItem( "Envelope Editor", "E" ) )
                ctx.env_editors.add( ctx );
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
        if ( ImGui::BeginMenu( "Config" ) ) {
            if ( ImGui::MenuItem( "Save Config..." ) ) w.config.openSaveDialog();
            if ( ImGui::MenuItem( "Load Config..." ) ) w.config.openLoadDialog();
            ImGui::Separator();
            if ( ImGui::MenuItem( "View Runstring", nullptr, w.runstring.open ) ) {
                w.runstring.open = !w.runstring.open;
                if ( w.runstring.open )
                    w.runstring.refresh( ctx.solver );
            }
            ImGui::EndMenu();
        }
        if ( ImGui::BeginMenu( "Layout" ) ) {
            const std::string out_dir = ctx.solver.system.filehandler.outputPath;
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
