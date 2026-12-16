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
#include "gui/widgets/kit.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/render/panel_export.hpp"
#include "gui/windows/detail/fft_window_util.hpp"
#include "gui/windows/tracked_points.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/widgets/layout_widgets.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Analysis;
using namespace PHOENIX::Gui::fft_util;

void TrackedPointsWindow::renderAnalysisTab( GuiContext& ctx ) {
    auto& points = ctx.tracked_points.points;

    sectionHeader( "Extra plots and overlays" );
    struct ToggleCell {
        const char* label;   ///< Text drawn before the switch.
        bool*       value;   ///< State the switch edits.
        const char* id;      ///< ImGui id of the switch.
        const char* tooltip; ///< Hover text.
    };
    const ToggleCell cells[] = {
        { "Chirp fit on tracks", &fft_ui_.overlay_chirp, "##an_chirp",
          "Overlay the linear df/dt fit on each track (Peak track plot)." },
        { "Growth fit on amplitude", &fft_ui_.overlay_growth, "##an_grow",
          "Overlay the exponential growth/decay envelope on the amplitude axis." },
        { "Linewidth (FWHM) plot", &fft_ui_.show_fwhm, "##an_fwhm",
          "Extra plot: linewidth (FWHM) vs time, to see line narrowing." },
        { "Relative power plot", &fft_ui_.show_relpow, "##an_rel",
          "Extra plot: relative power share of each track vs time." },
        { "Mode spacing plot", &fft_ui_.show_spacing, "##an_sp",
          "Extra plot: |f_a - f_b| between two activated tracks of one point." },
    };
    const float gap    = ImGui::GetStyle().ItemSpacing.x;
    float       cell_w = 0.f;
    for ( const auto& c : cells ) cell_w = std::max( cell_w, ImGui::CalcTextSize( c.label ).x );
    cell_w += gap + Layout::px( 46.f ) + 3.f * gap;
    const int   cols   = std::max( 1, (int)( ( ImGui::GetContentRegionAvail().x + gap ) / cell_w ) );
    const float x0     = ImGui::GetCursorPosX();
    int         cell   = 0;
    const auto  place  = [&]() {
        if ( cell % cols ) ImGui::SameLine( x0 + (float)( cell % cols ) * cell_w );
        ++cell;
    };
    for ( const auto& c : cells ) {
        place();
        (void)labeledSwitch( c.label, *c.value, c.id, c.tooltip );
    }

    place();
    float onset_frac = spectral_cfg_.onset_frac;
    (void)inlineFloat( "Onset fraction", "##an_onset", &onset_frac, Layout::fieldMd(), "%.2f" );
    onset_frac = std::clamp( onset_frac, 0.f, 1.f );
    if ( onset_frac != spectral_cfg_.onset_frac ) {
        spectral_cfg_.onset_frac = onset_frac;
        markSpectralEdited();
    }
    attachTooltip( "Onset = first time a track's amplitude reaches this fraction of its max." );

    std::vector<int> pts_with_tracks;
    for ( const auto& [i, c] : fft_ui_.cache ) {
        int n = 0;
        for ( const auto& tr : c.tracker.tracks ) if ( tr.alive ) ++n;
        if ( n >= 2 ) pts_with_tracks.push_back( i );
    }
    sectionHeader( "Spacing pair" );
    if ( pts_with_tracks.empty() ) {
        ImGui::TextDisabled( "Follow at least two peaks of one point (Peaks tab) to pick a spacing pair." );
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
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled( "Spacing:" );
        ImGui::SameLine();
        if ( choice( "##an_sp_pt", pname_ptrs.data(), (int)pname_ptrs.size(), sel, Layout::fieldLg() ) )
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
            if ( choice( id.c_str(), tptrs.data(), (int)tptrs.size(), s2, Layout::fieldXs() ) ) cur = tids[s2];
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
        attachTooltip( "Track pair whose |\xce\x94""f| is shown in the spacing plot." );
    }

    sectionHeader( "Track summary" );

    if ( beginDataTable( "##an_tbl", {
            { "Point" },
            { "Track" },
            { "Chirp (1/ps\xc2\xb2)" },
            { axisLabel( "Growth", Unit::Kind::Frequency ).c_str() },
            { axisLabel( "FWHM", Unit::Kind::Frequency ).c_str() },
            { "Rel. power" },
            { axisLabel( "Onset", Unit::Kind::Time ).c_str() } },
            ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX,
            ImVec2( 0.f, std::max( Layout::px( 120.f ), ImGui::GetContentRegionAvail().y ) ) ) ) {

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
                ImGui::TableSetColumnIndex( 2 ); ImGui::TextUnformatted( formatValue( (double)sum.chirp, Unit::Kind::Generic, false ).c_str() );
                ImGui::TableSetColumnIndex( 3 ); ImGui::TextUnformatted( formatValue( (double)sum.growth, Unit::Kind::Generic, false ).c_str() );
                ImGui::TableSetColumnIndex( 4 ); ImGui::TextUnformatted( formatValue( (double)sum.mean_fwhm, Unit::Kind::Generic, false ).c_str() );
                ImGui::TableSetColumnIndex( 5 );
                if ( !tr.rel_power.empty() ) ImGui::Text( "%.3f", (double)sum.last_rel_power );
                else ImGui::TextUnformatted( "--" );
                ImGui::TableSetColumnIndex( 6 );
                if ( !std::isnan( sum.onset ) ) ImGui::Text( "%.3f", (double)sum.onset );
                else ImGui::TextUnformatted( "--" );
            }
        }
        endDataTable();
    }
}

void TrackedPointsWindow::renderWindowFnMenu() {
    static const std::array<std::string, 4> kWinTypeNames = [] {
        std::array<std::string, 4> labels;
        for ( std::size_t k = 0; k < labels.size(); ++k ) {
            labels[k] = PHOENIX::Analysis::kWindowFnNames[k];
            labels[k][0] = (char)std::toupper( (unsigned char)labels[k][0] );
        }
        return labels;
    }();

    SpectralConfig edit = spectral_cfg_;
    const SegmentItem win_items[] = { { kWinTypeNames[0].c_str(), Theme::accent() },
                                      { kWinTypeNames[1].c_str(), Theme::accent() },
                                      { kWinTypeNames[2].c_str(), Theme::accent() },
                                      { kWinTypeNames[3].c_str(), Theme::accent() } };
    (void)segmentedSingle( "##tev_wftype", win_items, 4, edit.window_fn_type );
    attachTooltip( "Window function shape" );
    ImGui::NewLine();
    if ( edit.window_fn_type == WindowFnGaussian ) {
        (void)inlineFloat( "Width (\xcf\x83)", "##tev_wfsig", &edit.window_fn_sigma, Layout::fieldMd(), "%.2f" );
        edit.window_fn_sigma = std::clamp( edit.window_fn_sigma, 0.05f, 0.99f );
        attachTooltip( "Gaussian width as fraction of half-window (0.4 = standard)" );
        (void)inlineInt( "Order (N)", "##tev_wfpow", &edit.window_fn_power, 1, 20, Layout::fieldXs() );
        edit.window_fn_power = std::clamp( edit.window_fn_power, 1, 20 );
        attachTooltip( "Super-Gaussian order N: exp(-(x\xc2\xb2/\xcf\x83\xc2\xb2)^N)\nN=1: standard Gaussian  N\xe2\x89\xab" "1: flat-top" );
    }
    (void)labeledSwitch( "Apply window before the FFT", edit.apply_smoothing, "##tev_wfapp",
                         "Multiply each point's samples by this window before computing its spectrum" );
    (void)labeledSwitch( "Also show on the time series", smooth_preview_, "##tev_wfprev",
                         "Multiply the Time Evolution plot by the window too, so the plot shows what the FFT sees" );
    if ( !( edit == spectral_cfg_ ) ) {
        spectral_cfg_ = edit;
        markSpectralEdited();
    }

    const int wfn_n = std::max( 2, hist_window_ );
    std::vector<float> wfn_curve, wfn_x( wfn_n );
    buildWindowFn( wfn_curve, wfn_n, spectral_cfg_.window_fn_type, spectral_cfg_.window_fn_sigma,
                   spectral_cfg_.window_fn_power );
    for ( int i = 0; i < wfn_n; ++i ) wfn_x[i] = (float)i;

    if ( ImPlot::BeginPlot( "##tev_wfn_prev", ImVec2( Layout::px( 340.f ), Layout::px( 130.f ) ), ImPlotFlags_NoLegend ) ) {
        ImPlot::SetupAxis( ImAxis_X1, "Sample index", ImPlotAxisFlags_None );
        ImPlot::SetupAxis( ImAxis_Y1, "Weight",       ImPlotAxisFlags_None );
        ImPlot::SetupAxisLimits( ImAxis_Y1, -0.05, 1.05, ImGuiCond_Always );
        ImPlotSpec spec; spec.LineColor = Theme::warning(); spec.LineWeight = 2.f;
        ImPlot::PlotLine( kWinTypeNames[spectral_cfg_.window_fn_type].c_str(), wfn_x.data(), wfn_curve.data(), wfn_n, spec );
        ImPlot::EndPlot();
    }
}

}

#endif
