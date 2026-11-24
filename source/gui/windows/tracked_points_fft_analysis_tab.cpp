/**
 * @file tracked_points_fft_analysis_tab.cpp
 * @brief "Time Evolution FFT" popout: the Analysis tab and the Window-function tab.
 */

#ifdef SFML_RENDER

#include "gui/windows/tracked_points_window.hpp"

#include "analysis/vocabulary.hpp"

#include <algorithm>
#include <array>
#include <cctype>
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

    float onset_frac = spectral_cfg_.onset_frac;
    (void)inlineFloat( "Onset frac", "##an_onset", &onset_frac, 120.f, "%.2f" );
    onset_frac = std::clamp( onset_frac, 0.f, 1.f );
    if ( onset_frac != spectral_cfg_.onset_frac ) {
        spectral_cfg_.onset_frac = onset_frac;
        markSpectralEdited();
    }
    attachTooltip( "Onset = first time a track's amplitude reaches this fraction of its max." );
    ImGui::Separator();

    std::vector<int> pts_with_tracks;
    for ( const auto& [i, c] : fft_ui_.cache ) {
        int n = 0;
        for ( const auto& tr : c.tracker.tracks ) if ( tr.alive ) ++n;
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
        for ( const auto& tr : fft_ui_.cache.at( fft_ui_.space_point ).tracker.tracks )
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

        for ( const auto& [i, c] : fft_ui_.cache ) {
            if ( !points[i].enabled ) continue;
            for ( const auto& tr : c.tracker.tracks ) {
                if ( !tr.alive || tr.freq.size() < 3 ) continue;
                const TrackSummary sum = summarizeTrack( tr, c.cfg.onset_frac );

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                ImGui::PushStyleColor( ImGuiCol_Text, trackColor( tr.id ) );
                ImGui::TextUnformatted( c.point_name.c_str() );
                ImGui::PopStyleColor();
                ImGui::TableSetColumnIndex( 1 ); ImGui::TextUnformatted( tr.label.c_str() );
                ImGui::TableSetColumnIndex( 2 ); ImGui::Text( "%.3e", (double)sum.chirp );
                ImGui::TableSetColumnIndex( 3 ); ImGui::Text( "%.3e", (double)sum.growth );
                ImGui::TableSetColumnIndex( 4 ); ImGui::Text( "%.3e", (double)sum.mean_fwhm );
                ImGui::TableSetColumnIndex( 5 );
                if ( !tr.rel_power.empty() ) ImGui::Text( "%.3f", (double)sum.last_rel_power );
                else ImGui::TextUnformatted( "--" );
                ImGui::TableSetColumnIndex( 6 );
                if ( !std::isnan( sum.onset ) ) ImGui::Text( "%.3f", (double)sum.onset );
                else ImGui::TextUnformatted( "--" );
            }
        }
        ImGui::EndTable();
    }
}

void TrackedPointsWindow::renderWindowFnPanel() {
    ImGui::Separator();
    static const std::array<std::string, 4> kWinTypeNames = [] {
        std::array<std::string, 4> labels;
        for ( std::size_t k = 0; k < labels.size(); ++k ) {
            labels[k] = PHOENIX::Analysis::kWindowFnNames[k];
            labels[k][0] = (char)std::toupper( (unsigned char)labels[k][0] );
        }
        return labels;
    }();

    auto body_windowfn = [&]() {
        SpectralConfig edit = spectral_cfg_;
        const SegmentItem win_items[] = { { kWinTypeNames[0].c_str(), Theme::accent() },
                                          { kWinTypeNames[1].c_str(), Theme::accent() },
                                          { kWinTypeNames[2].c_str(), Theme::accent() },
                                          { kWinTypeNames[3].c_str(), Theme::accent() } };
        (void)segmentedSingle( "##tev_wftype", win_items, 4, edit.window_fn_type );
        attachTooltip( "Window function shape" );
        if ( edit.window_fn_type == WindowFnGaussian ) {
            ImGui::SameLine();
            (void)inlineFloat( "\xcf\x83", "##tev_wfsig", &edit.window_fn_sigma, 130.f, "%.2f" );
            edit.window_fn_sigma = std::clamp( edit.window_fn_sigma, 0.05f, 0.99f );
            attachTooltip( "Gaussian width as fraction of half-window (0.4 = standard)" );
            ImGui::SameLine();
            (void)inlineInt( "N", "##tev_wfpow", &edit.window_fn_power, 1, 20, 55.f );
            edit.window_fn_power = std::clamp( edit.window_fn_power, 1, 20 );
            attachTooltip( "Super-Gaussian order N: exp(-(x\xc2\xb2/\xcf\x83\xc2\xb2)^N)\nN=1: standard Gaussian  N\xe2\x89\xab" "1: flat-top" );
        }
        ImGui::SameLine();
        (void)toggleChip( "Apply Smoothing##tev_wfapp", edit.apply_smoothing, Theme::accent() );
        attachTooltip( "Apply this window function to the data before computing the FFT" );
        ImGui::SameLine();
        (void)toggleChip( "Apply to Preview##tev_wfprev", smooth_preview_, Theme::accent() );
        attachTooltip( "Also multiply the time-series plots by the window function\n"
                       "(affects the Time Evolution window's main plot)" );
        if ( !( edit == spectral_cfg_ ) ) {
            spectral_cfg_ = edit;
            markSpectralEdited();
        }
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
    buildWindowFn( wfn_curve, wfn_n, spectral_cfg_.window_fn_type, spectral_cfg_.window_fn_sigma,
                   spectral_cfg_.window_fn_power );
    for ( int i = 0; i < wfn_n; ++i ) wfn_x[i] = (float)i;

    if ( ImPlot::BeginPlot( "##tev_wfn_prev", ImVec2( -1.f, 130.f ) ) ) {
        ImPlot::SetupAxis( ImAxis_X1, "Sample index", ImPlotAxisFlags_None );
        ImPlot::SetupAxis( ImAxis_Y1, "Weight",       ImPlotAxisFlags_None );
        ImPlot::SetupAxisLimits( ImAxis_Y1, -0.05, 1.05, ImGuiCond_Always );
        { ImPlotSpec _s; _s.LineColor = ImVec4( 0.9f, 0.7f, 0.2f, 1.f ); _s.LineWeight = 2.f;
          ImPlot::PlotLine( kWinTypeNames[spectral_cfg_.window_fn_type].c_str(),
                            wfn_x.data(), wfn_curve.data(), wfn_n, _s ); }
        ImPlot::EndPlot();
    }
}

}

#endif
