#ifdef SFML_RENDER

#include "source/gui/sfml/windows/menu_bar.hpp"

#include "imgui.h"
#include "source/gui/sfml/core/gui_context.hpp"
#include "source/gui/sfml/envelope/envelope_editor_window.hpp"
#include "source/gui/sfml/windows/window_registry.hpp"

namespace PHOENIX::Gui {

void MenuBar::render( GuiContext& ctx ) {
    auto& w = ctx.windows;

    if ( ImGui::BeginMainMenuBar() ) {
        if ( ImGui::BeginMenu( "Windows" ) ) {
            if ( ImGui::MenuItem( "Parameters...", nullptr, w.parameters.open ) )
                w.parameters.open = !w.parameters.open;
            ImGui::MenuItem( "Plots",          nullptr, &w.plots.open );
            ImGui::MenuItem( "Envelopes",      nullptr, &w.envelope_plots.open );
            ImGui::MenuItem( "Time Evolution", nullptr, &w.tracked_points.open );
            ImGui::MenuItem( "Kymograph",      nullptr, &w.tracked_cuts.open );
            ImGui::MenuItem( "Benchmarking",   nullptr, &w.benchmark.open );
            ImGui::MenuItem( "Timeline",       nullptr, &w.timeline.open );
            if ( ImGui::MenuItem( "Envelope Editor", "E" ) )
                ctx.env_editors.add( ctx );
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
        ImGui::EndMainMenuBar();
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
