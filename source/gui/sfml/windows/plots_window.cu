#ifdef SFML_RENDER

#include "source/gui/sfml/windows/plots_window.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>
#include "imgui.h"
#include "implot.h"
#include "source/gui/sfml/core/gui_context.hpp"
#include "source/gui/sfml/panels/panel_manager.hpp"
#include "source/gui/sfml/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void PlotsWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 420, 420 ), ImGuiCond_FirstUseEver );
    ImGui::Begin( "Plots", &open );

    // Global window slider for all panels
    histWindowSlider( "##hw_plots", hist_window_, 10, MatrixPanel::kMaxHist );
    attachTooltip( "Number of history samples to display for all panels" );
    ImGui::Separator();

    for ( auto& p : ctx.panels.panels ) {
        if ( p.hist_max.empty() ) continue;
        const int total_p  = (int)p.hist_max.size();
        const int window_p = std::min( hist_window_, total_p );
        const int offset_p = total_p - window_p;
        std::vector<float> maxv( p.hist_max.begin() + offset_p, p.hist_max.end() );
        char overlay[64];
        snprintf( overlay, sizeof( overlay ), "max=%.3e", maxv.back() );
        ImGui::Text( "%s  %s", stripImGuiId( p.title ).c_str(), overlay );
        const std::string plt_id = "##plt_" + p.title;
        if ( ImPlot::BeginPlot( plt_id.c_str(), ImVec2( -1, 55 ),
                                ImPlotFlags_NoTitle | ImPlotFlags_NoLegend |
                                ImPlotFlags_NoMouseText | ImPlotFlags_NoBoxSelect ) ) {
            ImPlot::SetupAxes( nullptr, nullptr, ImPlotAxisFlags_NoDecorations, ImPlotAxisFlags_NoDecorations | ImPlotAxisFlags_AutoFit );
            ImPlot::PlotLine( ( "##plt_line_" + p.title ).c_str(), maxv.data(), (int)maxv.size() );
            ImPlot::EndPlot();
        }
        ImGui::Separator();
    }

    ImGui::End();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
