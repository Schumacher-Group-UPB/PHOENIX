/**
 * @file tracked_points_fft_peaks_tab.cpp
 * @brief "Time Evolution FFT" popout: the Peaks tab, peak-track activation and the per-graph CSV export.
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
#include "analysis/csv.hpp"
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
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/widgets/layout_widgets.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Analysis;
using namespace PHOENIX::Gui::fft_util;

void TrackedPointsWindow::writePointFiles( GuiContext& ctx, std::initializer_list<PointFile> kinds ) {
    auto* eng = ctx.analysisEngine();
    const auto& points = ctx.tracked_points.points;
    const std::string dir = exportDir( ctx.system(), ExportKind::Csv );
    int written = 0;
    if ( eng ) {
        auto lock = ctx.solver_ctl.displayLock();
        for ( const auto& [i, c] : fft_ui_.cache ) {
            if ( !points[i].enabled ) continue;
            for ( PointFile kind : kinds )
                if ( !eng->writePointFile( points[i].engine_idx, kind, dir ).empty() ) ++written;
        }
    }
    last_export_.set( written > 0 ? ( "Saved " + std::to_string( written ) + " file(s) to " + dir )
                : "No data to export" );
}

void TrackedPointsWindow::exportPeakGraph( GuiContext& ctx, PeakGraph graph ) {
    switch ( graph ) {
        case PeakGraph::Spectrum: writePointFiles( ctx, { PointFile::Spectrum } );     return;
        case PeakGraph::Scatter:  writePointFiles( ctx, { PointFile::Scatter } );      return;
        case PeakGraph::PeakFft:  writePointFiles( ctx, { PointFile::DriftSpectra } ); return;
        case PeakGraph::Spacing:  break;
        default:                  writePointFiles( ctx, { PointFile::Peaks } );        return;
    }

    const auto it = fft_ui_.cache.find( fft_ui_.space_point );
    if ( it == fft_ui_.cache.end() ) {
        last_export_.set( "No data to export" );
        return;
    }
    const PointPeakTrack* a = nullptr;
    const PointPeakTrack* b = nullptr;
    for ( const auto& tr : it->second.tracker.tracks ) {
        if ( tr.id == fft_ui_.space_a ) a = &tr;
        if ( tr.id == fft_ui_.space_b ) b = &tr;
    }
    std::vector<float> t, df;
    if ( a && b && a != b ) trackSpacing( *a, *b, t, df );
    std::vector<std::vector<std::string>> rows;
    for ( std::size_t k = 0; k < t.size(); ++k ) {
        char tb[48], db[48];
        std::snprintf( tb, sizeof( tb ), "%.6g", (double)t[k] );
        std::snprintf( db, sizeof( db ), "%.6g", (double)df[k] );
        rows.push_back( { tb, db } );
    }
    if ( rows.empty() ) {
        last_export_.set( "No data to export" );
        return;
    }
    const std::string dir   = exportDir( ctx.system(), ExportKind::Csv );
    const std::string fname = uniqueExportPath( dir, sanitiseFileComponent( it->second.point_name ) + "_spacing.csv" );
    last_export_.set( PHOENIX::Analysis::writeCsvFile( fname, { "t", "df_1ps" }, rows ) ? ( "Saved: " + fname )
                : ( "ERROR: could not write " + fname ) );
}

void TrackedPointsWindow::renderPeaksTab( GuiContext& ctx ) {
    auto& points = ctx.tracked_points.points;

    auto body_peaks = [&]() {
        SpectralConfig edit = spectral_cfg_;
        (void)inlineFloat( "Threshold", "##pk_thr", &edit.threshold_rel, Layout::fieldXl(), "%.2f" );
        edit.threshold_rel = std::clamp( edit.threshold_rel, 0.01f, 0.5f );
        attachTooltip( "Peak detection threshold, relative to the spectrum maximum" );
        ImGui::SameLine();
        (void)inlineInt( "Max", "##pk_mx", &edit.max_peaks, 1, 32, Layout::fieldXs() );
        edit.max_peaks = std::clamp( edit.max_peaks, 1, 32 );
        ImGui::SameLine();
        (void)inlineFloat( "Tol", "##pk_tol", &edit.track_tolerance, Layout::fieldMd(), "%.4f" );
        edit.track_tolerance = std::clamp( edit.track_tolerance, 0.f, 5.f );
        attachTooltip( "Association window for frequency-continuation tracking (1/ps).\n"
                       "0 = automatic, 2.5\xc3\x97" " the spectrum resolution (df)." );
        ImGui::SameLine();
        (void)inlineInt( "Gap", "##pk_gap", &edit.max_gap, 1, 100, Layout::fieldXs() );
        attachTooltip( "Frames a track survives unmatched before it is dropped." );
        ImGui::SameLine();
        (void)labeledSwitch( "Auto track new peaks", edit.auto_track_new, "##pk_auto" );
        attachTooltip( "Automatically activate any newly detected peak, following it by\n"
                       "frequency continuity (up to the per-point track cap). A track is\n"
                       "only created for a peak not already followed within the tolerance." );
        if ( !( edit == spectral_cfg_ ) ) {
            spectral_cfg_ = edit;
            markSpectralEdited();
        }
        ImGui::SameLine();
        if ( dangerButton( ICON_ROTATE_LEFT "  Reset peak analysis##pk_reset" ) ) {
            if ( auto* eng = ctx.analysisEngine() ) {
                auto lock = ctx.solver_ctl.displayLock();
                for ( const auto& tp : points ) eng->resetPointPeaks( tp.engine_idx );
            }
            fft_ui_.dirty = true;
        }
        attachTooltip( "Clear every tracked peak (mapped tracks + scatter) for all points.\n"
                       "Peak detection parameters are left unchanged." );
    };

    windowToolbarBegin();
    toolbarPopover( "peaks", ICON_NODES, "Detection", body_peaks, ToolbarSide::Left,
                    "Peak detection and tracking parameters" );
    windowToolbarEnd();

    ImGui::PushTextWrapPos( 0.f );
    ImGui::TextDisabled( "Switch a peak on in the Follow column to track it over time by frequency continuity "
                         "(up to %d peaks per point).", spectral_cfg_.max_tracks );
    ImGui::PopTextWrapPos();

    for ( const auto& [i, c] : fft_ui_.cache ) {
        const auto& peaks = c.peaks;
        if ( peaks.size() >= 2 ) {
            ImGui::TextDisabled( "%s: \xce\x94""f = %.4g 1/ps", c.point_name.c_str(),
                                 (double)std::fabs( peaks[0].freq - peaks[1].freq ) );
        }
    }

    bool any_peaks = false;
    for ( const auto& [i, c] : fft_ui_.cache )
        if ( !c.peaks.empty() ) { any_peaks = true; break; }
    if ( !any_peaks ) {
        (void)emptyState( ICON_CHART_LINE, "No peaks detected yet. Peaks appear once the spectrum has a line above the "
                                           "detection threshold; lower it under Detection, or let the run record more samples." );
        return;
    }

    if ( beginDataTable( "##pk_tbl", {
            { "Follow" },
            { "Point" },
            { axisLabel( "Freq", Unit::Kind::Frequency ).c_str() },
            { "Amplitude" },
            { axisLabel( "FWHM", Unit::Kind::Frequency ).c_str() },
            { "Q" },
            { "Relative power" } },
            ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX,
            ImVec2( 0.f, std::max( Layout::px( 120.f ), ImGui::GetContentRegionAvail().y ) ) ) ) {
        for ( const auto& [i, c] : fft_ui_.cache ) {
            if ( i < 0 || i >= (int)points.size() ) continue;
            const auto& peaks = c.peaks;
            if ( peaks.empty() ) continue;
            const float tol = trackTolerance( c.cfg, c.spectrum );
            const bool times_ok = !points[i].times.empty();
            for ( const auto& p : peaks ) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                const bool tracked_now   = c.tracker.follows( p.freq, tol );
                bool       tracked_state = tracked_now;
                char idbuf[32];
                std::snprintf( idbuf, sizeof( idbuf ), "##pk_trk_%d_%d", i, p.bin );
                if ( toggleChip( idbuf, tracked_state, Theme::accent() ) && ( times_ok || !tracked_state ) )
                    setPeakFollowed( ctx, i, p, tracked_state );
                attachTooltip( tracked_now
                        ? "Stop tracking this peak." : "Track this peak over time." );
                if ( ImGui::IsItemHovered() && !tracked_now && !times_ok )
                    showTooltipf( "No sample time yet \xe2\x80\x94 wait for the point to record data." );

                ImGui::TableSetColumnIndex( 1 );
                ImGui::PushStyleColor( ImGuiCol_Text, c.col );
                ImGui::TextUnformatted( c.point_name.c_str() );
                ImGui::PopStyleColor();
                ImGui::TableSetColumnIndex( 2 ); ImGui::Text( "%.5f", (double)p.freq );
                ImGui::TableSetColumnIndex( 3 ); ImGui::Text( "%.3e", (double)p.amplitude );
                ImGui::TableSetColumnIndex( 4 ); ImGui::Text( "%.3e", (double)p.fwhm );
                ImGui::TableSetColumnIndex( 5 ); ImGui::Text( "%.2f", (double)p.q );
                ImGui::TableSetColumnIndex( 6 ); ImGui::Text( "%.2f", (double)p.rel_power );
            }
        }
        endDataTable();
    }
}

}

#endif
