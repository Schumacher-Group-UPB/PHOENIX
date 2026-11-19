/**
 * @file tracked_points_fft_window.cpp
 * @brief "Time Evolution FFT" popout: window frame, toolbar and frame-level orchestration.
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

void TrackedPointsWindow::renderFftWindow( GuiContext& ctx ) {
    if ( !show_fft_ ) return;
    auto& points = ctx.tracked_points.points;
    if ( points.empty() ) return;

    ImGui::SetNextWindowSize( ImVec2( 760, 620 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, kTimeEvolutionFftWindowId, &show_fft_ ) ) {
        endWindow();
        return;
    }

    if ( !fft_ui_.cadence_seeded ) {
        fft_ui_.cadence.interval_s = 0.5f;
        fft_ui_.cadence_seeded     = true;
    }

    renderFftToolbar( ctx );
    ImGui::Separator();

    const bool data_changed = fftInputsChanged( points );
    if ( fftCadenceDue( fft_ui_.cadence, fft_ui_.last_time,
                        fft_ui_.cache.empty() || data_changed ) )
        rebuildFftSpectra( ctx );

    if ( fft_ui_.band_lo >= fft_ui_.band_hi )
        std::swap( fft_ui_.band_lo, fft_ui_.band_hi );

    const int   n_rows = 1 + ( fft_ui_.show_peak_track ? 1 : 0 )
                           + ( fft_ui_.show_peak_track_fft ? 1 : 0 )
                           + ( fft_ui_.show_fwhm    ? 1 : 0 )
                           + ( fft_ui_.show_relpow  ? 1 : 0 )
                           + ( fft_ui_.show_spacing ? 1 : 0 );
    const float avail_h = ImGui::GetContentRegionAvail().y;
    const float max_sub = std::max( 120.f, avail_h * 0.92f );
    fft_ui_.subplot_h   = std::clamp( fft_ui_.subplot_h, 100.f, max_sub );
    const float sub_h   = fft_ui_.subplot_h;

    renderFftSubplots( ctx, n_rows, sub_h );

    (void)draggableSplitterV( "##tevfft_split", fft_ui_.subplot_h, 100.f, max_sub );

    ImGui::Separator();

    tabBar( ctx, "##tevfft_tabs", fftTabs( ctx ) );

    endWindow();
}

void TrackedPointsWindow::renderFftToolbar( GuiContext& ctx ) {
    auto body_spectrum = [&]() {
        const SegmentItem db_items[] = { { "Linear", Theme::accent() },
                                         { "Log",    Theme::accent() },
                                         { "dB",     Theme::accent() } };
        (void)segmentedSingle( "##tevfft_db", db_items, 3, fft_ui_.db_mode );
        attachTooltip( "Amplitude scale: linear, log10, or dB re: the line's own maximum" );
        ImGui::SameLine();
        (void)toggleChip( "Peaks##tevfft_pks", fft_ui_.show_peaks, Theme::accent() );
        attachTooltip( "Annotate the detected peaks on the spectrum" );
        ImGui::SameLine();
        (void)toggleChip( "Peak track##tevfft_trk", fft_ui_.show_peak_track, Theme::accent() );
        attachTooltip( "Plot each activated peak's frequency over time. Activate a peak in\n"
                       "the Peaks tab (the \xe2\x80\x98Track\xe2\x80\x98 toggle); peaks are followed by\n"
                       "frequency continuity within a tolerance window. A short-time Fourier\n"
                       "readout: the spectrum is already computed over the trailing window." );
        ImGui::SameLine();
        if ( fft_ui_.show_peak_track ) {
            (void)toggleChip( "Amp##tevfft_amp", fft_ui_.show_amplitude, Theme::accent() );
            attachTooltip( "Show the dominant peak amplitude on the secondary Y axis" );
            ImGui::SameLine();
            const SegmentItem mode_items[] = { { "Mapped",  Theme::accent() },
                                               { "Scatter", Theme::accent() } };
            (void)segmentedSingle( "##tevfft_mode", mode_items, 2, fft_ui_.peak_track_mode );
            attachTooltip( "Mapped: follow peaks by frequency continuity.\n"
                           "Scatter: plot every detected peak as a point (energy\n"
                           "landscape), with no association between frames." );
            ImGui::SameLine();
        }
        (void)toggleChip( "Peak FFT##tevfft_pfft", fft_ui_.show_peak_track_fft, Theme::accent() );
        attachTooltip( "FFT of the peak-frequency track: slow modulation of the\n"
                       "oscillation frequency (needs a few tracked peak samples)" );
        ImGui::SameLine();
        (void)toggleChip( "Band##tevfft_band", fft_ui_.show_band, Theme::accent() );
        attachTooltip( "Drag the two band lines on the spectrum; the Cursor tab\n"
                       "reports the integrated band power per point" );
    };

    auto body_export = [&]() {
        ImGui::TextDisabled( "Export:" );
        ImGui::SameLine();
        if ( ghostButton( "Spectrum CSV##gev_spec" ) )
            exportPeakGraph( ctx, PeakGraph::Spectrum );
        if ( fft_ui_.show_peak_track ) {
            ImGui::SameLine();
            const bool scat = fft_ui_.peak_track_mode == 1;
            if ( ghostButton( scat ? "Scatter CSV##gev_scat" : "Track CSV##gev_trk" ) )
                exportPeakGraph( ctx, scat ? PeakGraph::Scatter : PeakGraph::PeakTrack );
        }
        if ( fft_ui_.show_peak_track_fft ) {
            ImGui::SameLine();
            if ( ghostButton( "Peak FFT CSV##gev_pfft" ) )
                exportPeakGraph( ctx, PeakGraph::PeakFft );
        }
        if ( fft_ui_.show_fwhm ) {
            ImGui::SameLine();
            if ( ghostButton( "FWHM CSV##gev_fwhm" ) )
                exportPeakGraph( ctx, PeakGraph::Fwhm );
        }
        if ( fft_ui_.show_relpow ) {
            ImGui::SameLine();
            if ( ghostButton( "Share CSV##gev_rel" ) )
                exportPeakGraph( ctx, PeakGraph::RelPow );
        }
        if ( fft_ui_.show_spacing ) {
            ImGui::SameLine();
            if ( ghostButton( "Spacing CSV##gev_sp" ) )
                exportPeakGraph( ctx, PeakGraph::Spacing );
        }
        ImGui::SameLine();
        if ( ghostButton( "Save PNG##tevfft_png" ) ) {
            const std::string saved = saveWindowPng( ctx, "fft", "time_evolution",
                                                     "spectrum", (double)ctx.system().p.t );
            last_export_age_ = 0.f;
            last_export_     = saved.empty() ? "ERROR: could not write FFT PNG" : ( "Saved: " + saved );
        }
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Save the FFT window to a PNG (captures the whole window)" );
        exportStatusLine( last_export_, last_export_age_ );
    };

    auto body_plot = [&]() {
        ImGui::TextDisabled( "Spectrum" );
        ImGui::SameLine();
        (void)autoscaleButtons( "##fft_auto_spec", fft_ui_.fft_follow );
        if ( fft_ui_.show_peak_track ) {
            ImGui::SameLine();
            ImGui::TextDisabled( "Track" );
            ImGui::SameLine();
            (void)autoscaleButtons( "##fft_auto_trk", fft_ui_.peak_follow );
        }
        if ( fft_ui_.show_peak_track_fft ) {
            ImGui::SameLine();
            ImGui::TextDisabled( "Peak FFT" );
            ImGui::SameLine();
            (void)autoscaleButtons( "##fft_auto_pfft", fft_ui_.peakfft_follow );
        }
        if ( fft_ui_.show_fwhm ) {
            ImGui::SameLine();
            ImGui::TextDisabled( "FWHM" );
            ImGui::SameLine();
            (void)autoscaleButtons( "##fft_auto_fwhm", fft_ui_.fwhm_follow );
        }
        if ( fft_ui_.show_relpow ) {
            ImGui::SameLine();
            ImGui::TextDisabled( "Share" );
            ImGui::SameLine();
            (void)autoscaleButtons( "##fft_auto_relpow", fft_ui_.relpow_follow );
        }
        if ( fft_ui_.show_spacing ) {
            ImGui::SameLine();
            ImGui::TextDisabled( "Spacing" );
            ImGui::SameLine();
            (void)autoscaleButtons( "##fft_auto_sp", fft_ui_.spacing_follow );
        }
        ImGui::SameLine();
        (void)fftCadenceRow( "##tevfft_rate", fft_ui_.cadence );
    };

    auto body_buffer = [&]() {
        int& max_hist = ctx.tracked_points.max_hist;
        HistoryWindowControl h{ hist_window_, max_hist };
        const int old_max = max_hist;
        if ( historyWindowRow( "##tevfft_win", h, 220.f ) ) {
            hist_window_ = h.window;
            ctx.tracked_points.setMaxHist( ctx, h.max );
            if ( h.max < old_max )
                trimHistoryLocked( ctx, h.max );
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
    item( "Spectrum", &fft_card_spectrum_, ICON_CHART_LINE,   "Spectrum##bb_fft_spec",   body_spectrum );
    item( "Plot",     &fft_card_plot_,     ICON_CHART_SIMPLE, "Plot##bb_fft_plot",       body_plot );
    item( "Buffer",   &fft_card_buffer_,   ICON_CROP,         "Buffer##bb_fft_buffer",   body_buffer );
    item( "Export",   &fft_card_export_,   ICON_DOWNLOAD,     "Export##bb_fft_export",   body_export );
    toolbarBubbleBarEnd();
}

bool TrackedPointsWindow::fftInputsChanged( const std::vector<TrackedPoint>& points ) const {
    bool changed = ( (int)points.size() != fft_ui_.n_points_seen );
    for ( int i = 0; i < (int)points.size() && !changed; ++i ) {
        const auto& tp = points[i];
        if ( !tp.enabled || tp.times.size() < 2 ) continue;
        const int fft_w = std::min( hist_window_, (int)tp.times.size() );
        const int off   = (int)tp.times.size() - fft_w;
        const auto it   = fft_ui_.cache.find( i );
        if ( it == fft_ui_.cache.end() ||
             it->second.win_offset != off || it->second.win_n != fft_w ||
             it->second.mask_seen != tp.fft_mask ) {
            changed = true;
            break;
        }
    }
    return changed;
}

std::vector<TabPage> TrackedPointsWindow::fftTabs( GuiContext& ctx ) {
    (void)ctx;
    return {
        { "Peaks",    [this]( GuiContext& c ) { renderPeaksTab( c ); } },
        { "Cursor",   [this]( GuiContext& c ) { renderCursorTab( c ); } },
        { "Analysis", [this]( GuiContext& c ) { renderAnalysisTab( c ); } },
        { "Window",   [this]( GuiContext& ) { renderWindowFnPanel(); } },
    };
}

}

#endif
