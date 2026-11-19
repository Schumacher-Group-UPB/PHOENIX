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

std::vector<SpectralPeak> TrackedPointsWindow::pointPeaks( int idx ) const {
    const auto it = fft_ui_.cache.find( idx );
    if ( it == fft_ui_.cache.end() || it->second.comps.empty() )
        return {};
    return analyzeSpectralPeaks( it->second.freq, it->second.comps[0].second.second,
                                 fft_ui_.peak_threshold, fft_ui_.max_peaks );
}

bool TrackedPointsWindow::addPeakTrack( TrackedPoint& tp,
                                        const PHOENIX::Analysis::SpectralPeak& peak ) {
    if ( tp.times.empty() ) return false;
    if ( (int)tp.peak_tracks.size() >= TrackedPoint::kMaxTracks ) return false;
    TrackedPoint::PeakTrack tr;
    tr.id = tp.next_peak_id++;
    char lbl[8];
    std::snprintf( lbl, sizeof( lbl ), "P%d", tr.id );
    tr.label    = lbl;
    tr.color    = trackColor( tr.id );
    tr.last_freq = peak.freq;
    tr.gap       = 0;
    tr.t.push_back( tp.times.back() );
    tr.freq.push_back( peak.freq );
    tr.amp.push_back( peak.amplitude );
    tr.fwhm.push_back( peak.fwhm );
    tr.q.push_back( peak.q );
    tr.rel_power.push_back( peak.rel_power );
    tp.peak_tracks.push_back( std::move( tr ) );
    return true;
}

void TrackedPointsWindow::exportPeakGraph( GuiContext& ctx, PeakGraph graph ) {
    const std::string dir = exportDir( ctx.system(), ExportKind::Csv );
    auto fmt = []( double v, const char* spec ) {
        char b[48];
        std::snprintf( b, sizeof( b ), spec, v );
        return std::string( b );
    };

    auto& points = ctx.tracked_points.points;
    std::string kind;
    std::vector<std::string> header;
    std::vector<std::vector<std::string>> rows;

    auto pointName = [&]( int i ) {
        const auto it = fft_ui_.cache.find( i );
        return ( it != fft_ui_.cache.end() ) ? it->second.point_name : std::string( "?" );
    };

    switch ( graph ) {
        case PeakGraph::Spectrum: {
            if ( fft_ui_.cache.empty() ) {
                last_export_age_ = 0.f;
                last_export_ = "No spectrum data to export";
                return;
            }
            kind = "fft";
            header = { "freq_1ps" };
            for ( const auto& [i, c] : fft_ui_.cache ) {
                header.push_back( c.point_name + "_mag" );
                header.push_back( c.point_name + "_phase" );
            }
            const std::size_t n = fft_ui_.cache.begin()->second.freq.size();
            rows.reserve( n );
            for ( std::size_t k = 0; k < n; ++k ) {
                std::vector<std::string> row{ fmt( (double)fft_ui_.cache.begin()->second.freq[k], "%.6g" ) };
                for ( const auto& [i, c] : fft_ui_.cache ) {
                    if ( k < c.freq.size() && k < c.bins.size() ) {
                        const auto& z = c.bins[k];
                        row.push_back( fmt( (double)( std::abs( z ) / (double)c.win_n ), "%.6g" ) );
                        row.push_back( fmt( (double)std::arg( z ), "%.6g" ) );
                    } else {
                        row.push_back( "" );
                        row.push_back( "" );
                    }
                }
                rows.push_back( std::move( row ) );
            }
            break;
        }
        case PeakGraph::PeakTrack: {
            kind = "peak_track";
            header = { "point", "track", "t", "freq_1ps", "amplitude" };
            for ( int i = 0; i < (int)points.size(); ++i ) {
                auto& tp = points[i];
                if ( !tp.enabled ) continue;
                const std::string pn = pointName( i );
                for ( const auto& tr : tp.peak_tracks ) {
                    if ( !tr.alive ) continue;
                    const std::size_t n = std::min( { tr.t.size(), tr.freq.size(), tr.amp.size() } );
                    for ( std::size_t k = 0; k < n; ++k )
                        rows.push_back( { pn, tr.label, fmt( (double)tr.t[k], "%.6g" ),
                                          fmt( (double)tr.freq[k], "%.6g" ),
                                          fmt( (double)tr.amp[k], "%.6g" ) } );
                }
            }
            break;
        }
        case PeakGraph::Scatter: {
            kind = "scatter";
            header = { "point", "t", "freq_1ps", "amplitude" };
            for ( int i = 0; i < (int)points.size(); ++i ) {
                auto& tp = points[i];
                if ( !tp.enabled ) continue;
                const std::string pn = pointName( i );
                const std::size_t n = std::min( { tp.scat_t.size(), tp.scat_freq.size(),
                                                  tp.scat_amp.size() } );
                for ( std::size_t k = 0; k < n; ++k )
                    rows.push_back( { pn, fmt( (double)tp.scat_t[k], "%.6g" ),
                                      fmt( (double)tp.scat_freq[k], "%.6g" ),
                                      fmt( (double)tp.scat_amp[k], "%.6g" ) } );
            }
            break;
        }
        case PeakGraph::PeakFft: {
            kind = "peak_fft";
            header = { "point", "track", "freq_1ps", "amplitude" };
            for ( int i = 0; i < (int)points.size(); ++i ) {
                if ( !points[i].enabled ) continue;
                const auto it = fft_ui_.cache.find( i );
                if ( it == fft_ui_.cache.end() ) continue;
                const std::string pn = it->second.point_name;
                for ( const auto& tr : points[i].peak_tracks ) {
                    if ( !tr.alive ) continue;
                    const auto pit = it->second.track_pkfft.find( tr.id );
                    if ( pit == it->second.track_pkfft.end() ) continue;
                    for ( const auto& [f, m] : pit->second )
                        rows.push_back( { pn, tr.label, fmt( (double)f, "%.6g" ),
                                          fmt( (double)m, "%.6g" ) } );
                }
            }
            break;
        }
        case PeakGraph::Fwhm:
        case PeakGraph::RelPow: {
            const bool fwhm = ( graph == PeakGraph::Fwhm );
            kind = fwhm ? "fwhm" : "rel_power";
            header = { "point", "track", "t", fwhm ? "fwhm_1ps" : "rel_power" };
            for ( int i = 0; i < (int)points.size(); ++i ) {
                auto& tp = points[i];
                if ( !tp.enabled ) continue;
                const std::string pn = pointName( i );
                for ( const auto& tr : tp.peak_tracks ) {
                    if ( !tr.alive ) continue;
                    const std::deque<float>& y = fwhm ? tr.fwhm : tr.rel_power;
                    const std::size_t n = std::min( tr.t.size(), y.size() );
                    for ( std::size_t k = 0; k < n; ++k )
                        rows.push_back( { pn, tr.label, fmt( (double)tr.t[k], "%.6g" ),
                                          fmt( (double)y[k], "%.6g" ) } );
                }
            }
            break;
        }
        case PeakGraph::Spacing: {
            kind = "spacing";
            header = { "t", "df" };
            if ( fft_ui_.space_point >= 0 && fft_ui_.space_point < (int)points.size() ) {
                const auto& tp = points[fft_ui_.space_point];
                if ( tp.enabled ) {
                    const TrackedPoint::PeakTrack* a = nullptr;
                    const TrackedPoint::PeakTrack* b = nullptr;
                    for ( const auto& tr : tp.peak_tracks ) {
                        if ( tr.id == fft_ui_.space_a ) a = &tr;
                        if ( tr.id == fft_ui_.space_b ) b = &tr;
                    }
                    if ( a && b && a != b ) {
                        const auto tb = toVec( b->t ); const auto fb = toVec( b->freq );
                        const auto& ta = a->t; const auto& fa = a->freq;
                        const float dt_a = ( ta.size() >= 2 )
                            ? ( ta.back() - ta.front() ) / (float)( ta.size() - 1 ) : 1.f;
                        const float tol = 0.5f * std::fabs( dt_a );
                        for ( std::size_t k = 0; k < ta.size() && k < fa.size(); ++k ) {
                            if ( tb.empty() ) break;
                            auto itr = std::lower_bound( tb.begin(), tb.end(), ta[k] );
                            std::size_t j = (std::size_t)( itr - tb.begin() );
                            if ( j >= tb.size() ) { if ( tb.empty() ) break; j = tb.size() - 1; }
                            else if ( j > 0 && std::fabs( tb[j] - ta[k] ) > std::fabs( tb[j - 1] - ta[k] ) )
                                --j;
                            if ( j >= fb.size() ) continue;
                            if ( std::fabs( tb[j] - ta[k] ) > tol ) continue;
                            rows.push_back( { fmt( (double)ta[k], "%.6g" ),
                                              fmt( (double)std::fabs( fa[k] - fb[j] ), "%.6g" ) } );
                        }
                    }
                }
            }
            break;
        }
    }

    if ( rows.empty() && kind != "fft" ) {
        last_export_age_ = 0.f;
        last_export_ = "No data in this graph to export";
        return;
    }
    const std::string fname = uniqueExportPath( dir,
        exportFileName( "Time Evolution FFT", kind.c_str(), ctx.system().p.t, kind.c_str(), "csv" ) );
    last_export_age_ = 0.f;
    last_export_ = writeCsvFile( fname, header, rows ) ? ( "Saved: " + fname )
                                                      : ( "ERROR: could not write " + fname );
}

void TrackedPointsWindow::renderPeaksTab( GuiContext& ctx ) {
    auto& points = ctx.tracked_points.points;

    auto body_peaks = [&]() {
        (void)inlineFloat( "Threshold", "##pk_thr", &fft_ui_.peak_threshold, 180.f, "%.2f" );
        fft_ui_.peak_threshold = std::clamp( fft_ui_.peak_threshold, 0.01f, 0.5f );
        attachTooltip( "Peak detection threshold, relative to the spectrum maximum" );
        ImGui::SameLine();
        (void)inlineInt( "Max", "##pk_mx", &fft_ui_.max_peaks, 1, 32, 60.f );
        fft_ui_.max_peaks = std::clamp( fft_ui_.max_peaks, 1, 32 );
        ImGui::SameLine();
        (void)inlineFloat( "Tol", "##pk_tol", &fft_ui_.track_tolerance, 100.f, "%.4f" );
        fft_ui_.track_tolerance = std::clamp( fft_ui_.track_tolerance, 0.f, 5.f );
        attachTooltip( "Association window for frequency-continuation tracking (1/ps).\n"
                       "Auto-seeded to ~2.5\u00c3\x97 the spectrum resolution (df); 0 = reseed." );
        ImGui::SameLine();
        (void)inlineInt( "Gap", "##pk_gap", &fft_ui_.max_gap, 1, 100, 60.f );
        attachTooltip( "Frames a track survives unmatched before it is dropped." );
        ImGui::SameLine();
        (void)labeledSwitch( "Auto track new peaks", fft_ui_.auto_track_new, "##pk_auto" );
        attachTooltip( "Automatically activate any newly detected peak, following it by\n"
                       "frequency continuity (up to the per-point track cap). A track is\n"
                       "only created for a peak not already followed within the tolerance." );
        ImGui::SameLine();
        if ( dangerButton( ICON_ROTATE_LEFT "  Reset peak analysis##pk_reset" ) ) {
            for ( auto& tp : points ) {
                tp.peak_tracks.clear();
                tp.next_peak_id = 1;
                tp.scat_t.clear(); tp.scat_freq.clear(); tp.scat_amp.clear();
                tp.scat_fwhm.clear(); tp.scat_q.clear(); tp.scat_rel_power.clear();
            }
            fft_ui_.cache.clear();
            fft_ui_.n_points_seen = -1;
        }
        attachTooltip( "Clear every tracked peak (mapped tracks + scatter) for all points.\n"
                       "Peak detection parameters are left unchanged." );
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
    item( "Peaks", &fft_card_peaks_, ICON_NODES, "Peaks##bb_fft_peaks", body_peaks );
    toolbarBubbleBarEnd();

    ImGui::TextDisabled( "Click the \xe2\x80\x98Track\xe2\x80\x98 toggle on a peak to follow it over time "
                         "(frequency-continuation). Up to %d peaks per point.", TrackedPoint::kMaxTracks );
    ImGui::Separator();

    bool any_spacing = false;
    for ( const auto& [i, c] : fft_ui_.cache ) {
        const auto peaks = pointPeaks( i );
        if ( peaks.size() >= 2 ) {
            ImGui::TextDisabled( "%s: \xce\x94""f = %.4g 1/ps", c.point_name.c_str(),
                                 (double)std::fabs( peaks[0].freq - peaks[1].freq ) );
            any_spacing = true;
        }
    }
    if ( !any_spacing )
        ImGui::TextDisabled( "Detect at least two peaks to see their spacing." );

    if ( ImGui::BeginTable( "##pk_tbl", 7,
            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
            ImGuiTableFlags_ScrollX ) ) {
        ImGui::TableSetupScrollFreeze( 0, 1 );
        ImGui::TableSetupColumn( "Track" );
        ImGui::TableSetupColumn( "Point" );
        ImGui::TableSetupColumn( "Freq (1/ps)" );
        ImGui::TableSetupColumn( "|Amp|" );
        ImGui::TableSetupColumn( "FWHM (1/ps)" );
        ImGui::TableSetupColumn( "Q" );
        ImGui::TableSetupColumn( "rel. power" );
        ImGui::TableHeadersRow();
        for ( const auto& [i, c] : fft_ui_.cache ) {
            if ( i < 0 || i >= (int)points.size() ) continue;
            const auto peaks = pointPeaks( i );
            if ( peaks.empty() ) continue;
            const float df = ( c.freq.size() >= 2 ) ? ( c.freq[1] - c.freq[0] ) : 1.f;
            const float tol = ( fft_ui_.track_tolerance > 0.f )
                ? fft_ui_.track_tolerance : 2.5f * df;
            auto& tp = points[i];
            const bool times_ok = !tp.times.empty();
            for ( const auto& p : peaks ) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                const bool tracked_now   = isTracking( tp, p.freq, tol );
                bool       tracked_state = tracked_now;
                char idbuf[32];
                std::snprintf( idbuf, sizeof( idbuf ), "##pk_trk_%d_%d", i, p.bin );
                if ( toggleChip( idbuf, tracked_state, Theme::accent() ) ) {
                    if ( tracked_state ) {
                        if ( !times_ok ) {  }
                        else {
                            (void)addPeakTrack( tp, p );
                        }
                    } else {
                        for ( auto it = tp.peak_tracks.begin(); it != tp.peak_tracks.end(); ++it )
                            if ( it->alive && std::fabs( it->last_freq - p.freq ) <= tol ) {
                                tp.peak_tracks.erase( it );
                                break;
                            }
                    }
                }
                if ( ImGui::IsItemHovered() )
                    ImGui::SetTooltip( tracked_now
                        ? "Stop tracking this peak." : "Track this peak over time." );
                if ( ImGui::IsItemHovered() && !tracked_now && !times_ok )
                    ImGui::SetTooltip( "No sample time yet \xe2\x80\x94 wait for the point to record data." );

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
        ImGui::EndTable();
    }
}

}

#endif
