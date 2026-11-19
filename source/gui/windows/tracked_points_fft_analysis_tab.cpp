/**
 * @file tracked_points_fft_analysis_tab.cpp
 * @brief "Time Evolution FFT" popout: the Analysis tab and the Window-function tab.
 */

#ifdef SFML_RENDER

#include "gui/windows/tracked_points_window.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#include "implot.h"
#include "solver/solver.hpp"
#include "analysis/spectrum.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/render/panel_export.hpp"
#include "gui/windows/detail/fft_window_util.hpp"
#include "gui/windows/tracked_points.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Analysis;
using namespace PHOENIX::Gui::fft_util;

void TrackedPointsWindow::renderAnalysisTab( GuiContext& ctx ) {
    auto& points = ctx.tracked_points.points;

    (void)toggleChip( "Chirp fit##an_chirp", fft_ui_.overlay_chirp, Theme::accent() );
    attachTooltip( "Overlay the linear df/dt fit on each track (Peak track sub-plot)." );
    ImGui::SameLine();
    (void)toggleChip( "Growth fit##an_grow", fft_ui_.overlay_growth, Theme::accent() );
    attachTooltip( "Overlay the exponential growth/decay envelope (\xcf\x82) on the amplitude axis." );
    ImGui::SameLine();
    (void)toggleChip( "FWHM##an_fwhm", fft_ui_.show_fwhm, Theme::accent() );
    attachTooltip( "Extra row: linewidth (FWHM) vs time \xe2\x80\x94 line narrowing." );
    ImGui::SameLine();
    (void)toggleChip( "Rel. power##an_rel", fft_ui_.show_relpow, Theme::accent() );
    attachTooltip( "Extra row: relative power share vs time." );
    ImGui::SameLine();
    (void)toggleChip( "Mode spacing##an_sp", fft_ui_.show_spacing, Theme::accent() );
    attachTooltip( "Extra row: |f_a \xe2\x88\x92 f_b| between two activated tracks of one point." );

    (void)inlineFloat( "Onset frac", "##an_onset", &fft_ui_.onset_frac, 120.f, "%.2f" );
    fft_ui_.onset_frac = std::clamp( fft_ui_.onset_frac, 0.f, 1.f );
    attachTooltip( "Onset = first time a track's amplitude reaches this fraction of its max." );
    ImGui::Separator();

    std::vector<int> pts_with_tracks;
    for ( int i = 0; i < (int)points.size(); ++i ) {
        int n = 0;
        for ( const auto& tr : points[i].peak_tracks ) if ( tr.alive ) ++n;
        if ( n >= 2 ) pts_with_tracks.push_back( i );
    }
    if ( pts_with_tracks.empty() ) {
        ImGui::TextDisabled( "Activate at least two peaks on one point to pick a spacing pair." );
    } else {
        std::vector<std::string> pname_strs;
        std::vector<const char*> pname_ptrs;
        for ( int i : pts_with_tracks ) {
            const auto it = fft_ui_.cache.find( i );
            pname_strs.push_back( it != fft_ui_.cache.end() ? it->second.point_name : "?" );
        }
        for ( auto& s : pname_strs ) pname_ptrs.push_back( s.c_str() );
        bool valid = false;
        for ( int i : pts_with_tracks ) if ( i == fft_ui_.space_point ) valid = true;
        if ( !valid ) fft_ui_.space_point = pts_with_tracks.front();
        int sel = 0;
        for ( int k = 0; k < (int)pts_with_tracks.size(); ++k )
            if ( pts_with_tracks[k] == fft_ui_.space_point ) { sel = k; break; }
        ImGui::TextDisabled( "Spacing:" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 150.f );
        if ( ImGui::Combo( "##an_sp_pt", &sel, pname_ptrs.data(), (int)pname_ptrs.size() ) )
            fft_ui_.space_point = pts_with_tracks[sel];

        std::vector<int> tids;
        for ( const auto& tr : points[fft_ui_.space_point].peak_tracks )
            if ( tr.alive ) tids.push_back( tr.id );

        auto trackCombo = [&]( const std::string& id, int& cur ) {
            std::vector<std::string> tstrs;
            std::vector<const char*> tptrs;
            for ( int tid : tids ) tstrs.push_back( "P" + std::to_string( tid ) );
            for ( auto& s : tstrs ) tptrs.push_back( s.c_str() );
            int s2 = 0;
            for ( int k = 0; k < (int)tids.size(); ++k ) if ( tids[k] == cur ) { s2 = k; break; }
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 70.f );
            if ( ImGui::Combo( id.c_str(), &s2, tptrs.data(), (int)tptrs.size() ) ) cur = tids[s2];
        };
        trackCombo( "##an_sp_a", fft_ui_.space_a );
        trackCombo( "##an_sp_b", fft_ui_.space_b );
        const auto ia = std::find( tids.begin(), tids.end(), fft_ui_.space_a );
        const auto ib = std::find( tids.begin(), tids.end(), fft_ui_.space_b );
        if ( ia == tids.end() ) fft_ui_.space_a = tids[0];
        if ( ib == tids.end() ) fft_ui_.space_b = tids[ tids.size() > 1 ? 1 : 0 ];
        if ( fft_ui_.space_a == fft_ui_.space_b )
            fft_ui_.space_b = ( fft_ui_.space_a == tids[0] && tids.size() > 1 )
                ? tids[1] : tids[0];
        attachTooltip( "Track pair whose |\xce\x94""f| is shown in the spacing row." );
    }
    ImGui::Separator();

    if ( ImGui::BeginTable( "##an_tbl", 7,
            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
            ImGuiTableFlags_ScrollX ) ) {
        ImGui::TableSetupScrollFreeze( 0, 1 );
        ImGui::TableSetupColumn( "Point" );
        ImGui::TableSetupColumn( "Track" );
        ImGui::TableSetupColumn( "df/dt (1/ps)" );
        ImGui::TableSetupColumn( "\xcf\x82 (1/ps)" );
        ImGui::TableSetupColumn( "mean FWHM" );
        ImGui::TableSetupColumn( "rel. power" );
        ImGui::TableSetupColumn( "t onset" );
        ImGui::TableHeadersRow();

        for ( int i = 0; i < (int)points.size(); ++i ) {
            auto& tp = points[i];
            if ( !tp.enabled ) continue;
            const auto it = fft_ui_.cache.find( i );
            const std::string pn = ( it != fft_ui_.cache.end() ) ? it->second.point_name : "?";
            for ( const auto& tr : tp.peak_tracks ) {
                if ( !tr.alive || tr.freq.size() < 3 ) continue;
                const auto tv = toVec( tr.t );
                const auto fv = toVec( tr.freq );
                const auto av = toVec( tr.amp );

                const auto fit = fitline( tv, fv );
                const float chirp = fit.valid ? fit.slope : std::numeric_limits<float>::quiet_NaN();
                const float growth = growthRate( tv, av );
                const float onset  = firstOnset( tv, av, fft_ui_.onset_frac );

                double fw_sum = 0.0;
                for ( float w : tr.fwhm ) fw_sum += w;
                const float mean_fwhm = (float)( fw_sum / (double)std::max<size_t>( 1, tr.fwhm.size() ) );

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                ImGui::PushStyleColor( ImGuiCol_Text, tr.color );
                ImGui::TextUnformatted( pn.c_str() );
                ImGui::PopStyleColor();
                ImGui::TableSetColumnIndex( 1 ); ImGui::TextUnformatted( tr.label.c_str() );
                ImGui::TableSetColumnIndex( 2 ); ImGui::Text( "%.3e", (double)chirp );
                ImGui::TableSetColumnIndex( 3 ); ImGui::Text( "%.3e", (double)growth );
                ImGui::TableSetColumnIndex( 4 ); ImGui::Text( "%.3e", (double)mean_fwhm );
                ImGui::TableSetColumnIndex( 5 );
                if ( !tr.rel_power.empty() ) ImGui::Text( "%.3f", (double)tr.rel_power.back() );
                else ImGui::TextUnformatted( "--" );
                ImGui::TableSetColumnIndex( 6 );
                if ( !std::isnan( onset ) ) ImGui::Text( "%.3f", (double)onset );
                else ImGui::TextUnformatted( "--" );
            }
        }
        ImGui::EndTable();
    }
}

void TrackedPointsWindow::renderWindowFnPanel() {
    ImGui::Separator();
    static const char* kWinTypeNames[] = { "Gaussian", "Hann", "Blackman", "Flat" };

    auto body_windowfn = [&]() {
        const SegmentItem win_items[] = { { "Gaussian", Theme::accent() },
                                          { "Hann",     Theme::accent() },
                                          { "Blackman", Theme::accent() },
                                          { "Flat",     Theme::accent() } };
        (void)segmentedSingle( "##tev_wftype", win_items, 4, window_fn_type_ );
        attachTooltip( "Window function shape" );
        if ( window_fn_type_ == 0 ) {
            ImGui::SameLine();
            (void)inlineFloat( "\xcf\x83", "##tev_wfsig", &window_fn_sigma_, 130.f, "%.2f" );
            window_fn_sigma_ = std::clamp( window_fn_sigma_, 0.05f, 0.99f );
            attachTooltip( "Gaussian width as fraction of half-window (0.4 = standard)" );
            ImGui::SameLine();
            (void)inlineInt( "N", "##tev_wfpow", &window_fn_power_, 1, 20, 55.f );
            window_fn_power_ = std::clamp( window_fn_power_, 1, 20 );
            attachTooltip( "Super-Gaussian order N: exp(-(x\xc2\xb2/\xcf\x83\xc2\xb2)^N)\nN=1: standard Gaussian  N\xe2\x89\xab" "1: flat-top" );
        }
        ImGui::SameLine();
        (void)toggleChip( "Apply Smoothing##tev_wfapp", apply_smoothing_, Theme::accent() );
        attachTooltip( "Apply this window function to the data before computing the FFT" );
        ImGui::SameLine();
        (void)toggleChip( "Apply to Preview##tev_wfprev", smooth_preview_, Theme::accent() );
        attachTooltip( "Also multiply the time-series plots by the window function\n"
                       "(affects the Time Evolution window's main plot)" );
    };

    toolbarBubbleBarBegin( ToolbarExpandMode::InlineOriginal );
    auto item = [&]( const char* name, bool* flag, const char* icon, const char* label, auto&& body ) {
        if ( !*flag ) {
            if ( toolbarBubble( icon, label ) ) *flag = true;
        } else {
            toolbarCard( icon, name );
            body();
            if ( toolbarCardEnd() ) *flag = false;
        }
    };
    item( "Window", &fft_card_window_, ICON_SLIDERS, "Window##bb_fft_window", body_windowfn );
    toolbarBubbleBarEnd();

    const int wfn_n = std::max( 2, hist_window_ );
    std::vector<float> wfn_curve, wfn_x( wfn_n );
    buildWindowFn( wfn_curve, wfn_n, window_fn_type_, window_fn_sigma_, window_fn_power_ );
    for ( int i = 0; i < wfn_n; ++i ) wfn_x[i] = (float)i;

    if ( ImPlot::BeginPlot( "##tev_wfn_prev", ImVec2( -1.f, 130.f ) ) ) {
        ImPlot::SetupAxis( ImAxis_X1, "Sample index", ImPlotAxisFlags_None );
        ImPlot::SetupAxis( ImAxis_Y1, "Weight",       ImPlotAxisFlags_None );
        ImPlot::SetupAxisLimits( ImAxis_Y1, -0.05, 1.05, ImGuiCond_Always );
        { ImPlotSpec _s; _s.LineColor = ImVec4( 0.9f, 0.7f, 0.2f, 1.f ); _s.LineWeight = 2.f;
          ImPlot::PlotLine( kWinTypeNames[window_fn_type_],
                            wfn_x.data(), wfn_curve.data(), wfn_n, _s ); }
        ImPlot::EndPlot();
    }
}

}

#endif
