/**
 * @file tracked_points_fft_plots.cpp
 * @brief "Time Evolution FFT" popout: the stacked spectrum, peak-track, drift-FFT, FWHM, share and spacing plots.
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

namespace {

/**
 * @brief Index of a CompBits bit inside standardComponents().
 * @param[in] bit [unsigned] Single CompBits flag.
 * @return [int] Position of the flag, clamped to the six standard components.
 */
int compIndex( unsigned bit ) {
    int idx = 0;
    unsigned b = bit;
    while ( b > 1 ) { b >>= 1; ++idx; }
    return std::clamp( idx, 0, 5 );
}

/**
 * @brief Linear-fit overlay for one track, drawn across its own time span.
 * @param[in] label [const std::string&] Legend label of the overlay line.
 * @param[in] tr [const TrackedPoint::PeakTrack&] Track whose time span the line covers.
 * @param[in] fit [const LinearFit&] Fit to draw; nothing is drawn when it is invalid.
 * @param[in] col [const ImVec4&] Line colour.
 */
void plotFitLine( const std::string& label, const TrackedPoint::PeakTrack& tr,
                  const LinearFit& fit, const ImVec4& col ) {
    if ( !fit.valid || tr.t.size() < 2 ) return;
    const float t0 = tr.t.front(), t1 = tr.t.back();
    const float y0 = fit.slope * t0 + fit.intercept;
    const float y1 = fit.slope * t1 + fit.intercept;
    const float xs[2] = { t0, t1 };
    const float ys[2] = { y0, y1 };
    ImPlotSpec _s;
    _s.LineColor = col;
    _s.LineWeight = 1.f;
    ImPlot::PlotLine( label.c_str(), xs, ys, 2, _s );
}

}

void TrackedPointsWindow::renderFftSubplots( GuiContext& ctx, int n_rows, float sub_h ) {
    const auto& points = ctx.tracked_points.points;
    if ( ImPlot::BeginSubplots( "##tevfft_sub", n_rows, 1, ImVec2( -1.f, sub_h ) ) ) {
        plotFftSpectrum( points );
        if ( fft_ui_.show_peak_track )
            plotFftPeakTrack( points );
        if ( fft_ui_.show_peak_track_fft )
            plotFftPeakFft( points );
        if ( fft_ui_.show_fwhm )
            plotFftTrackSeries( points, "##fft_fwhm", "Time (ps)", "FWHM (1/ps)", fft_ui_.fwhm_follow,
                                &TrackedPoint::PeakTrack::fwhm );
        if ( fft_ui_.show_relpow )
            plotFftTrackSeries( points, "##fft_relpow", "Time (ps)", "rel. power", fft_ui_.relpow_follow,
                                &TrackedPoint::PeakTrack::rel_power );
        if ( fft_ui_.show_spacing )
            plotFftSpacing( points );
        ImPlot::EndSubplots();
    }
}

void TrackedPointsWindow::plotFftSpectrum( const std::vector<TrackedPoint>& points ) {
    if ( ImPlot::BeginPlot( "##fft_spec", ImVec2( -1.f, 0 ) ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( fft_ui_.fft_follow, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, "Frequency (1/ps)", xf );
        ImPlot::SetupAxis( ImAxis_Y1, "|Amplitude|", yf );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.2e" );
        if ( fft_ui_.db_mode == 1 )
            ImPlot::SetupAxisScale( ImAxis_Y1, ImPlotScale_Log10 );

        if ( fft_ui_.show_band ) {
            const auto lims = ImPlot::GetPlotLimits();
            const float xs[2] = { (float)fft_ui_.band_lo, (float)fft_ui_.band_hi };
            const float ys[2] = { (float)lims.Y.Max, (float)lims.Y.Max };
            ImPlotSpec bs;
            bs.FillColor  = ImVec4( 1.f, 1.f, 1.f, 0.12f );
            bs.LineColor  = ImVec4( 0.f, 0.f, 0.f, 0.f );
            ImPlot::PlotShaded( "##band", xs, ys, 2, lims.Y.Min, bs );
            ImPlot::DragLineX( 1, &fft_ui_.band_lo, ImVec4( 0.9f, 0.9f, 0.9f, 0.9f ), 1.4f );
            ImPlot::DragLineX( 2, &fft_ui_.band_hi, ImVec4( 0.9f, 0.9f, 0.9f, 0.9f ), 1.4f );
        }
        ImPlot::DragLineX( 0, &fft_ui_.cursor_f, ImVec4( 0.85f, 0.6f, 0.2f, 1.f ), 1.2f );

        for ( int i = 0; i < (int)points.size(); ++i ) {
            const auto& tp = points[i];
            if ( !tp.enabled ) continue;
            const auto it = fft_ui_.cache.find( i );
            if ( it == fft_ui_.cache.end() ) continue;
            const auto& c = it->second;

            float prim_max = 0.f;
            if ( !c.comps.empty() )
                for ( float m : c.comps[0].second.second ) prim_max = std::max( prim_max, m );

            for ( const auto& [bit, fm] : c.comps ) {
                const std::vector<float> disp = displayMag( fm.second, fft_ui_.db_mode );
                ImPlotSpec _s;
                _s.LineColor = ImVec4( tp.color.x, tp.color.y, tp.color.z, 0.9f );
                const std::string lbl = c.point_name + " " + standardComponents()[compIndex( bit )].suffix;
                ImPlot::PlotLine( lbl.c_str(), fm.first.data(), disp.data(), (int)disp.size(), _s );
            }

            if ( fft_ui_.show_peaks ) {
                const auto peaks = pointPeaks( i );
                for ( const auto& p : peaks ) {
                    char ann[24];
                    std::snprintf( ann, sizeof( ann ), "%.4g", (double)p.freq );
                    const float y = ( fft_ui_.db_mode == 2 )
                        ? toDb( p.amplitude, prim_max ) : p.amplitude;
                    ImPlot::Annotation( p.freq, y,
                                        ImVec4( tp.color.x, tp.color.y, tp.color.z, 1.f ),
                                        ImVec2( 0.f, -6.f ), true, "%s", ann );
                }
            }
        }
        breakFollowOnInteraction( fft_ui_.fft_follow );
        ImPlot::EndPlot();
    }
}

void TrackedPointsWindow::plotFftPeakTrack( const std::vector<TrackedPoint>& points ) {
    if ( ImPlot::BeginPlot( "##fft_ptrack", ImVec2( -1.f, 0 ) ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( fft_ui_.peak_follow, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, "Time (ps)", xf );
        ImPlot::SetupAxis( ImAxis_Y1, ( fft_ui_.peak_track_mode == 1 )
            ? "Peak freq (1/ps)  \xc2\xb7  colour = amplitude" : "Peak freq (1/ps)", yf );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.4e" );

        if ( fft_ui_.peak_track_mode == 1 ) {
            std::vector<float> xs, ys, amps;
            for ( int i = 0; i < (int)points.size(); ++i ) {
                const auto& tp = points[i];
                if ( !tp.enabled || tp.scat_t.empty() ) continue;
                const std::size_t n = std::min( { tp.scat_t.size(), tp.scat_freq.size(),
                                                  tp.scat_amp.size() } );
                for ( std::size_t k = 0; k < n; ++k ) {
                    xs.push_back( tp.scat_t[k] );
                    ys.push_back( tp.scat_freq[k] );
                    amps.push_back( tp.scat_amp[k] );
                }
            }
            if ( !xs.empty() ) {
                float amax = 0.f;
                for ( float a : amps ) amax = std::max( amax, a );
                constexpr int kNB = 10;
                for ( int b = 0; b < kNB; ++b ) {
                    std::vector<float> bx, by;
                    for ( std::size_t k = 0; k < xs.size(); ++k ) {
                        int bin = ( amax > 0.f ) ? (int)( amps[k] / amax * (float)kNB ) : ( kNB - 1 );
                        bin = std::clamp( bin, 0, kNB - 1 );
                        if ( bin == b ) { bx.push_back( xs[k] ); by.push_back( ys[k] ); }
                    }
                    if ( bx.empty() ) continue;
                    const ImVec4 col = ImPlot::SampleColormap( (float)b / (float)( kNB - 1 ) );
                    ImPlotSpec _s;
                    _s.LineColor       = col;
                    _s.Marker          = ImPlotMarker_Circle;
                    _s.MarkerFillColor = col;
                    _s.MarkerSize      = 3.f;
                    _s.LineWeight      = 0.f;
                    _s.Flags           = ImPlotItemFlags_NoLegend;
                    ImPlot::PlotScatter( "##scat", bx.data(), by.data(), (int)bx.size(), _s );
                }
            }
        } else {
            const bool need_y2 = fft_ui_.show_amplitude || fft_ui_.overlay_growth;
            if ( need_y2 ) ImPlot::SetupAxis( ImAxis_Y2, "Peak amplitude" );
            for ( int i = 0; i < (int)points.size(); ++i ) {
                const auto& tp = points[i];
                if ( !tp.enabled ) continue;
                const auto it = fft_ui_.cache.find( i );
                if ( it == fft_ui_.cache.end() ) continue;
                const std::string& pn = it->second.point_name;
                for ( const auto& tr : tp.peak_tracks ) {
                    if ( !tr.alive || tr.freq.size() < 2 ) continue;
                    const std::vector<float> tt = toVec( tr.t );
                    const std::vector<float> tf = toVec( tr.freq );
                    const std::string lbl = pn + " " + tr.label;
                    ImPlotSpec _s;
                    _s.LineColor  = tr.color;
                    _s.LineWeight = 1.6f;
                    ImPlot::PlotLine( lbl.c_str(), tt.data(), tf.data(), (int)tf.size(), _s );

                    if ( fft_ui_.show_amplitude && !tr.amp.empty() ) {
                        const std::vector<float> ta = toVec( tr.amp );
                        ImPlot::SetAxis( ImAxis_Y2 );
                        ImPlotSpec _s2 = _s;
                        _s2.LineWeight = 1.f;
                        _s2.LineColor = ImVec4( tr.color.x, tr.color.y, tr.color.z, 0.35f );
                        ImPlot::PlotLine( ( lbl + " amp" ).c_str(), tt.data(), ta.data(), (int)ta.size(), _s2 );
                        ImPlot::SetAxis( ImAxis_Y1 );
                    }
                    if ( fft_ui_.overlay_chirp ) {
                        const auto fit = fitline( tt, tf );
                        plotFitLine( ( lbl + " chirp" ).c_str(), tr, fit,
                                     ImVec4( 1.f, 1.f, 1.f, 0.75f ) );
                    }
                    if ( fft_ui_.overlay_growth && tr.amp.size() >= 3 ) {
                        const auto ta = toVec( tr.amp );
                        const float gam = growthRate( tt, ta );
                        if ( !std::isnan( gam ) && ta[0] > 1e-12f ) {
                            const float a0 = ta[0];
                            std::vector<float> yfit( tt.size() );
                            for ( size_t k = 0; k < tt.size(); ++k )
                                yfit[k] = a0 * std::exp( gam * ( tt[k] - tt.front() ) );
                            ImPlot::SetAxis( ImAxis_Y2 );
                            ImPlotSpec _s2 = _s;
                            _s2.LineWeight = 1.f;
                            _s2.LineColor = ImVec4( 1.f, 1.f, 1.f, 0.75f );
                            ImPlot::PlotLine( ( lbl + " growth" ).c_str(),
                                              tt.data(), yfit.data(), (int)yfit.size(), _s2 );
                            ImPlot::SetAxis( ImAxis_Y1 );
                        }
                    }
                }
            }
        }
        breakFollowOnInteraction( fft_ui_.peak_follow );
        ImPlot::EndPlot();
    }
}

void TrackedPointsWindow::plotFftPeakFft( const std::vector<TrackedPoint>& points ) {
    if ( ImPlot::BeginPlot( "##fft_pfft", ImVec2( -1.f, 0 ) ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( fft_ui_.peakfft_follow, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, "Freq of peak drift (1/ps)", xf );
        ImPlot::SetupAxis( ImAxis_Y1, "|Amp|", yf );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.2e" );
        if ( fft_ui_.db_mode == 1 )
            ImPlot::SetupAxisScale( ImAxis_Y1, ImPlotScale_Log10 );

        for ( int i = 0; i < (int)points.size(); ++i ) {
            const auto& tp = points[i];
            if ( !tp.enabled ) continue;
            const auto it = fft_ui_.cache.find( i );
            if ( it == fft_ui_.cache.end() ) continue;
            for ( const auto& tr : tp.peak_tracks ) {
                if ( !tr.alive ) continue;
                const auto pit = it->second.track_pkfft.find( tr.id );
                if ( pit == it->second.track_pkfft.end() || pit->second.empty() ) continue;
                std::vector<float> xs, ys;
                xs.reserve( pit->second.size() );
                ys.reserve( pit->second.size() );
                for ( const auto& [f, m] : pit->second ) { xs.push_back( f ); ys.push_back( m ); }
                const std::vector<float> disp = displayMag( ys, fft_ui_.db_mode );
                ImPlotSpec _s;
                _s.LineColor = tr.color;
                ImPlot::PlotLine( ( it->second.point_name + " " + tr.label + " FFT" ).c_str(),
                                  xs.data(), disp.data(), (int)xs.size(), _s );
            }
        }
        breakFollowOnInteraction( fft_ui_.peakfft_follow );
        ImPlot::EndPlot();
    }
}

void TrackedPointsWindow::plotFftTrackSeries( const std::vector<TrackedPoint>& points, const char* pid,
                                              const char* xlab, const char* ylab, AxisFollow& follow,
                                              std::deque<float> TrackedPoint::PeakTrack::* mem ) {
    if ( ImPlot::BeginPlot( pid, ImVec2( -1.f, 0 ) ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( follow, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, xlab, xf );
        ImPlot::SetupAxis( ImAxis_Y1, ylab, yf );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3e" );
        for ( int i = 0; i < (int)points.size(); ++i ) {
            const auto& tp = points[i];
            if ( !tp.enabled ) continue;
            const auto it = fft_ui_.cache.find( i );
            if ( it == fft_ui_.cache.end() ) continue;
            for ( const auto& tr : tp.peak_tracks ) {
                if ( !tr.alive ) continue;
                const std::vector<float> tv = toVec( tr.t );
                const std::vector<float> yv = toVec( tr.*mem );
                if ( tv.size() < 2 || yv.size() != tv.size() ) continue;
                ImPlotSpec _s; _s.LineColor = tr.color;
                ImPlot::PlotLine( ( it->second.point_name + " " + tr.label ).c_str(),
                                  tv.data(), yv.data(), (int)tv.size(), _s );
            }
        }
        breakFollowOnInteraction( follow );
        ImPlot::EndPlot();
    }
}

void TrackedPointsWindow::plotFftSpacing( const std::vector<TrackedPoint>& points ) {
    if ( ImPlot::BeginPlot( "##fft_spacing", ImVec2( -1.f, 0 ) ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( fft_ui_.spacing_follow, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, "Time (ps)", xf );
        ImPlot::SetupAxis( ImAxis_Y1, "\xce\x94""f (1/ps)", yf );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3e" );

        if ( fft_ui_.space_point >= 0 && fft_ui_.space_point < (int)points.size() ) {
            const auto& tp = points[fft_ui_.space_point];
            if ( tp.enabled ) {
                const TrackedPoint::PeakTrack* a = nullptr;
                const TrackedPoint::PeakTrack* b = nullptr;
                for ( const auto& tr : tp.peak_tracks ) {
                    if ( tr.id == fft_ui_.space_a ) a = &tr;
                    if ( tr.id == fft_ui_.space_b ) b = &tr;
                }
                if ( a && b && a != b && a->freq.size() >= 2 && b->freq.size() >= 2 ) {
                    const auto& ta = a->t; const auto& fa = a->freq;
                    const auto tb = toVec( b->t ); const auto fb = toVec( b->freq );
                    std::vector<float> ts, sp;
                    ts.reserve( ta.size() ); sp.reserve( ta.size() );
                    const float dt_a = ( ta.size() >= 2 )
                        ? ( ta.back() - ta.front() ) / (float)( ta.size() - 1 ) : 1.f;
                    const float tol = 0.5f * std::fabs( dt_a );
                    for ( size_t k = 0; k < ta.size() && k < fa.size(); ++k ) {
                        if ( tb.empty() ) break;
                        auto itr = std::lower_bound( tb.begin(), tb.end(), ta[k] );
                        size_t j = ( size_t )( itr - tb.begin() );
                        if ( j >= tb.size() ) { if ( tb.empty() ) break; j = tb.size() - 1; }
                        else if ( j > 0 &&
                                  std::fabs( tb[j] - ta[k] ) > std::fabs( tb[j - 1] - ta[k] ) )
                            --j;
                        if ( j >= fb.size() ) continue;
                        if ( std::fabs( tb[j] - ta[k] ) > tol ) continue;
                        ts.push_back( ta[k] );
                        sp.push_back( std::fabs( fa[k] - fb[j] ) );
                    }
                    if ( sp.size() >= 2 ) {
                        ImPlotSpec _s;
                        _s.LineColor = ImVec4( 1.f, 1.f, 1.f, 0.9f );
                        _s.LineWeight = 1.6f;
                        ImPlot::PlotLine( "\xce\x94""f", ts.data(), sp.data(), (int)sp.size(), _s );
                    }
                }
            }
        }
        breakFollowOnInteraction( fft_ui_.spacing_follow );
        ImPlot::EndPlot();
    }
}

}

#endif
