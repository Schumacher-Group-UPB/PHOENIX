#ifdef SFML_RENDER

#include "gui/windows/envelope_plot_window.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include "imgui.h"
#include "implot.h"
#include "core/types.hpp"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void EnvelopeHistorySet::build( SystemParameters& sys ) {
    histories.clear();
    if ( sys.use_pumps )
        histories.push_back( { "pump",      {}, {} } );
    if ( sys.use_pulses )
        histories.push_back( { "pulse",     {}, {} } );
    if ( sys.use_potentials )
        histories.push_back( { "potential", {}, {} } );
}

void EnvelopeHistorySet::sample( SystemParameters& sys, SolverControl& ctl ) {
    const float t = (float)sys.p.t;

    // temporal_envelope is rewritten by the solver thread every iteration
    // (updateTemporal). Resizing only happens under ScopedSolverPause (apply/
    // startup), so guarding the read with the display mutex prevents torn reads.
    auto lock = ctl.displayLock();

    auto record = [&]( EnvelopeHistory& h, const Envelope& env ) {
        if ( env.temporal_envelope.empty() ) return;
        float val_abs = 0.0f, val_re = 0.0f, val_im = 0.0f;
        for ( const auto& v : env.temporal_envelope ) {
            val_abs += (float)std::sqrt( (double)Math::abs2( v ) );
            val_re  += (float)Math::real( v );
            val_im  += (float)Math::imag( v );
        }
        h.times.push_back( t );
        h.values.push_back( val_abs );
        h.values_re.push_back( val_re );
        h.values_im.push_back( val_im );
        trimFront( h.times,     EnvelopeHistory::kMaxHist );
        trimFront( h.values,    EnvelopeHistory::kMaxHist );
        trimFront( h.values_re, EnvelopeHistory::kMaxHist );
        trimFront( h.values_im, EnvelopeHistory::kMaxHist );
    };

    for ( auto& h : histories ) {
        if      ( h.label == "pump"      ) record( h, sys.pump );
        else if ( h.label == "pulse"     ) record( h, sys.pulse );
        else if ( h.label == "potential" ) record( h, sys.potential );
    }
}

void EnvelopePlotWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    auto& sys = ctx.solver.system;

    ImGui::SetNextWindowSize( ImVec2( 500, 420 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Envelope Temporal", &open );

    auto& histories = ctx.env_histories.histories;
    if ( histories.empty() )
        ImGui::TextDisabled( "No time-dependent envelopes detected." );

    for ( auto& h : histories ) {
        if ( h.values.empty() ) continue;

        // Per-envelope window slider
        h.hist_window = std::max( 10, std::min( h.hist_window, EnvelopeHistory::kMaxHist ) );
        const int env_total  = (int)h.values.size();
        const int env_window = std::min( h.hist_window, env_total );
        const int env_offset = env_total - env_window;
        histWindowSlider( ( "##hw_env_" + h.label ).c_str(), h.hist_window,
                          10, EnvelopeHistory::kMaxHist );

        std::vector<float> abs_v( h.values.begin()    + env_offset, h.values.end()    );
        std::vector<float> re_v ( h.values_re.begin() + env_offset, h.values_re.end() );
        std::vector<float> im_v ( h.values_im.begin() + env_offset, h.values_im.end() );
        const int n = (int)abs_v.size();

        // Compute global min/max across all three series for consistent y axis
        float gmin = *std::min_element( abs_v.begin(), abs_v.end() );
        float gmax = *std::max_element( abs_v.begin(), abs_v.end() );
        if ( !re_v.empty() ) {
            gmin = std::min( gmin, *std::min_element( re_v.begin(), re_v.end() ) );
            gmax = std::max( gmax, *std::max_element( re_v.begin(), re_v.end() ) );
        }
        if ( !im_v.empty() ) {
            gmin = std::min( gmin, *std::min_element( im_v.begin(), im_v.end() ) );
            gmax = std::max( gmax, *std::max_element( im_v.begin(), im_v.end() ) );
        }
        if ( gmax - gmin < 1e-30f ) gmax = gmin + 1e-30f;

        // Legend
        ImGui::Text( "%s:", h.label.c_str() );
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, ImVec4( 1.f, 1.f, 1.f, 1.f ) );
        ImGui::Text( "abs" );
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, ImVec4( 0.3f, 1.f, 0.3f, 1.f ) );
        ImGui::Text( "re" );
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, ImVec4( 1.f, 0.5f, 0.1f, 1.f ) );
        ImGui::Text( "im" );
        ImGui::PopStyleColor();

        char overlay[64];
        snprintf( overlay, sizeof( overlay ), "abs=%.3e", abs_v.back() );
        ImGui::TextUnformatted( overlay );

        // Build time vector for the current window
        std::vector<float> t_v( h.times.begin() + env_offset, h.times.end() );
        const float  t_lo  = t_v.empty() ? 0.f : t_v.front();
        const float  t_hi  = t_v.empty() ? 1.f : t_v.back();
        const double t_now = (double)sys.p.t;

        const std::string plot_id = "##env_plot_" + h.label;
        if ( ImPlot::BeginPlot( plot_id.c_str(), ImVec2( -1, 80 ),
                                ImPlotFlags_NoTitle | ImPlotFlags_NoLegend | ImPlotFlags_NoMouseText | ImPlotFlags_NoBoxSelect ) ) {
            ImPlot::SetupAxes( "t (ps)", nullptr, ImPlotAxisFlags_None, ImPlotAxisFlags_NoDecorations );
            ImPlot::SetupAxisLimits( ImAxis_X1, t_lo, t_hi, ImPlotCond_Always );
            ImPlot::SetupAxisLimits( ImAxis_Y1, gmin, gmax, ImPlotCond_Always );
            { ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 1.f, 1.f, 1.f );
              ImPlot::PlotLine( ( "abs##" + h.label ).c_str(), t_v.data(), abs_v.data(), n, _s ); }
            if ( !re_v.empty() ) {
                ImPlotSpec _s; _s.LineColor = ImVec4( 0.3f, 1.f, 0.3f, 1.f );
                ImPlot::PlotLine( ( "re##" + h.label ).c_str(), t_v.data(), re_v.data(), n, _s );
            }
            if ( !im_v.empty() ) {
                ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 0.5f, 0.1f, 1.f );
                ImPlot::PlotLine( ( "im##" + h.label ).c_str(), t_v.data(), im_v.data(), n, _s );
            }
            // "Now" cursor: vertical dashed line at current simulation time
            if ( t_now >= t_lo && t_now <= t_hi ) {
                const double now_d = t_now;
                ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 1.f, 0.f, 0.7f ); _s.LineWeight = 1.f;
                ImPlot::PlotInfLines( ( "##now_" + h.label ).c_str(), &now_d, 1, _s );
            }
            ImPlot::EndPlot();
        }

        ImGui::Separator();
    }

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
