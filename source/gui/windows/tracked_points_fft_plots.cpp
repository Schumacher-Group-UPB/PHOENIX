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
#include "gui/widgets/value_format.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/core/layout_tokens.hpp"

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
 * @param[in] tr [const PointPeakTrack&] Track whose time span the line covers.
 * @param[in] fit [const LinearFit&] Fit to draw; nothing is drawn when it is invalid.
 * @param[in] col [const ImVec4&] Line colour.
 */
void plotFitLine( const std::string& label, const PointPeakTrack& tr,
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

bool TrackedPointsWindow::fftPlotEnabled( FftPlot plot ) const {
    switch ( plot ) {
        case FftPlot::PeakTrack: return fft_ui_.show_peak_track;
        case FftPlot::PeakFft:   return fft_ui_.show_peak_track_fft;
        case FftPlot::Fwhm:      return fft_ui_.show_fwhm;
        case FftPlot::RelPower:  return fft_ui_.show_relpow;
        case FftPlot::Spacing:   return fft_ui_.show_spacing;
        default:                 return true;
    }
}

void TrackedPointsWindow::drawFftPlot( FftPlot plot, const std::vector<TrackedPoint>& points, const ImVec2& size ) {
    switch ( plot ) {
        case FftPlot::Spectrum:  plotFftSpectrum( points, size ); break;
        case FftPlot::PeakTrack: plotFftPeakTrack( points, size ); break;
        case FftPlot::PeakFft:   plotFftPeakFft( points, size ); break;
        case FftPlot::Fwhm:
            plotFftTrackSeries( points, size, "##fft_fwhm", axisLabel( "Time", Unit::Kind::Time ).c_str(),
                                axisLabel( "FWHM", Unit::Kind::Frequency ).c_str(), fft_ui_.fwhm_follow, &PointPeakTrack::fwhm );
            break;
        case FftPlot::RelPower:
            plotFftTrackSeries( points, size, "##fft_relpow", axisLabel( "Time", Unit::Kind::Time ).c_str(), "rel. power",
                                fft_ui_.relpow_follow, &PointPeakTrack::rel_power );
            break;
        case FftPlot::Spacing:   plotFftSpacing( points, size ); break;
        default: break;
    }
}

void TrackedPointsWindow::renderFftPlots( GuiContext& ctx, float height ) {
    static const char* const kTabTitles[(int)FftPlot::Count] = { "Spectrum", "Peak track", "Peak FFT", "FWHM", "Rel. power", "Mode spacing" };
    const auto& points  = ctx.tracked_points.points;
    FftPlot     current = FftPlot::Spectrum;

    if ( !ImGui::BeginTabBar( "##tevfft_plot_tabs", ImGuiTabBarFlags_Reorderable | ImGuiTabBarFlags_FittingPolicyScroll ) ) return;
    for ( int i = 0; i < (int)FftPlot::Count; ++i ) {
        const FftPlot plot = (FftPlot)i;
        if ( !fftPlotEnabled( plot ) || fft_ui_.plot_floating[i] ) continue;
        const bool selected = ImGui::BeginTabItem( kTabTitles[i] );
        if ( ImGui::BeginPopupContextItem() ) {
            if ( ImGui::MenuItem( "Pop out into a window" ) ) fft_ui_.plot_floating[i] = true;
            ImGui::EndPopup();
        }
        if ( !selected ) continue;
        current = plot;
        drawFftPlot( plot, points, ImVec2( -1.f, std::max( Layout::px( 80.f ), height - ImGui::GetFrameHeightWithSpacing() ) ) );
        ImGui::EndTabItem();
    }
    if ( ImGui::TabItemButton( Icon::kPopOut, ImGuiTabItemFlags_Trailing | ImGuiTabItemFlags_NoTooltip ) )
        fft_ui_.plot_floating[(int)current] = true;
    attachTooltip( "Pop the selected plot out into its own window. Close that window to put it back." );
    ImGui::EndTabBar();
}

void TrackedPointsWindow::renderFloatingFftPlots( GuiContext& ctx ) {
    static const char* const kWindowTitles[(int)FftPlot::Count] = {
        "Spectrum plot###tevfft_float_spec", "Peak track plot###tevfft_float_track", "Peak FFT plot###tevfft_float_pfft",
        "FWHM plot###tevfft_float_fwhm", "Relative power plot###tevfft_float_rel", "Mode spacing plot###tevfft_float_sp" };
    const auto& points = ctx.tracked_points.points;
    for ( int i = 0; i < (int)FftPlot::Count; ++i ) {
        if ( !fft_ui_.plot_floating[i] || !fftPlotEnabled( (FftPlot)i ) ) continue;
        bool open = true;
        ImGui::SetNextWindowSize( ImVec2( Layout::px( 560.f ), Layout::px( 340.f ) ), ImGuiCond_FirstUseEver );
        if ( ImGui::Begin( kWindowTitles[i], &open ) ) {
            if ( points.empty() )
                (void)emptyState( Icon::kSpectrum, "No points tracked yet. Right-click a 2D matrix view to track a point." );
            else
                drawFftPlot( (FftPlot)i, points, ImVec2( -1.f, -1.f ) );
        }
        ImGui::End();
        if ( !open ) fft_ui_.plot_floating[i] = false;
    }
}

void TrackedPointsWindow::plotFftSpectrum( const std::vector<TrackedPoint>& points, const ImVec2& size ) {
    if ( ImPlot::BeginPlot( "##fft_spec", size ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( fft_ui_.fft_follow, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, axisLabel( "Frequency", Unit::Kind::Frequency ).c_str(), xf );
        ImPlot::SetupAxis( ImAxis_Y1, "|Amplitude|", yf );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.2e" );
        ImPlot::SetupLegend( ImPlotLocation_East, ImPlotLegendFlags_Outside );
        if ( fft_ui_.db_mode == 1 )
            ImPlot::SetupAxisScale( ImAxis_Y1, ImPlotScale_Log10 );

        if ( fft_ui_.show_band ) {
            const auto lims = ImPlot::GetPlotLimits();
            const float xs[2] = { (float)fft_ui_.band_lo, (float)fft_ui_.band_hi };
            const float ys[2] = { (float)lims.Y.Max, (float)lims.Y.Max };
            ImPlotSpec bs;
            bs.FillColor  = Theme::withAlpha( Theme::text(), 0.12f );
            bs.LineColor  = Theme::withAlpha( Theme::text(), 0.f );
            ImPlot::PlotShaded( "##band", xs, ys, 2, lims.Y.Min, bs );
            ImPlot::DragLineX( 1, &fft_ui_.band_lo, Theme::withAlpha( Theme::text(), 0.9f ), 1.4f );
            ImPlot::DragLineX( 2, &fft_ui_.band_hi, Theme::withAlpha( Theme::text(), 0.9f ), 1.4f );
        }
        ImPlot::DragLineX( 0, &fft_ui_.cursor_f, Theme::warning(), 1.2f );

        for ( int i = 0; i < (int)points.size(); ++i ) {
            const auto& tp = points[i];
            if ( !tp.enabled ) continue;
            const auto it = fft_ui_.cache.find( i );
            if ( it == fft_ui_.cache.end() ) continue;
            const auto& c = it->second;

            float prim_max = 0.f;
            if ( const auto* prim = c.spectrum.primaryMag() )
                for ( float m : *prim ) prim_max = std::max( prim_max, m );

            for ( const auto& [bit, fm] : c.spectrum.comps ) {
                const std::vector<float> disp = displayMag( fm.second, fft_ui_.db_mode );
                ImPlotSpec _s;
                _s.LineColor = Theme::withAlpha( tp.color, 0.9f );
                const std::string lbl = c.point_name + " " + standardComponents()[compIndex( bit )].suffix;
                ImPlot::PlotLine( lbl.c_str(), fm.first.data(), disp.data(), (int)disp.size(), _s );
            }

            if ( fft_ui_.show_peaks ) {
                for ( const auto& p : c.peaks ) {
                    char ann[24];
                    std::snprintf( ann, sizeof( ann ), "%.4g", (double)p.freq );
                    const float y = ( fft_ui_.db_mode == 2 )
                        ? toDb( p.amplitude, prim_max ) : p.amplitude;
                    ImPlot::Annotation( p.freq, y,
                                        Theme::withAlpha( tp.color, 1.f ),
                                        ImVec2( 0.f, -6.f ), true, "%s", ann );
                }
            }
        }
        breakFollowOnInteraction( fft_ui_.fft_follow );
        ImPlot::EndPlot();
    }
}

void TrackedPointsWindow::plotFftPeakTrack( const std::vector<TrackedPoint>& points, const ImVec2& size ) {
    if ( ImPlot::BeginPlot( "##fft_ptrack", size ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( fft_ui_.peak_follow, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, axisLabel( "Time", Unit::Kind::Time ).c_str(), xf );
        ImPlot::SetupAxis( ImAxis_Y1, ( fft_ui_.peak_track_mode == 1 )
            ? ( axisLabel( "Peak freq", Unit::Kind::Frequency ) + "  \xc2\xb7  colour = amplitude" ).c_str()
            : axisLabel( "Peak freq", Unit::Kind::Frequency ).c_str(), yf );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.4e" );

        if ( fft_ui_.peak_track_mode == 1 ) {
            std::vector<float> xs, ys, amps;
            for ( const auto& [i, c] : fft_ui_.cache ) {
                if ( !points[i].enabled ) continue;
                const auto& sc = c.tracker.scatter;
                const std::size_t n = std::min( { sc.t.size(), sc.freq.size(), sc.amp.size() } );
                for ( std::size_t k = 0; k < n; ++k ) {
                    xs.push_back( sc.t[k] );
                    ys.push_back( sc.freq[k] );
                    amps.push_back( sc.amp[k] );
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
                for ( const auto& tr : it->second.tracker.tracks ) {
                    if ( !tr.alive || tr.freq.size() < 2 ) continue;
                    const ImVec4 tcol = trackColor( tr.id );
                    const std::vector<float> tt = toVec( tr.t );
                    const std::vector<float> tf = toVec( tr.freq );
                    const std::string lbl = pn + " " + tr.label;
                    ImPlotSpec _s;
                    _s.LineColor  = tcol;
                    _s.LineWeight = 1.6f;
                    ImPlot::PlotLine( lbl.c_str(), tt.data(), tf.data(), (int)tf.size(), _s );

                    if ( fft_ui_.show_amplitude && !tr.amp.empty() ) {
                        const std::vector<float> ta = toVec( tr.amp );
                        ImPlot::SetAxis( ImAxis_Y2 );
                        ImPlotSpec _s2 = _s;
                        _s2.LineWeight = 1.f;
                        _s2.LineColor = Theme::withAlpha( tcol, 0.35f );
                        ImPlot::PlotLine( ( lbl + " amp" ).c_str(), tt.data(), ta.data(), (int)ta.size(), _s2 );
                        ImPlot::SetAxis( ImAxis_Y1 );
                    }
                    if ( fft_ui_.overlay_chirp ) {
                        const auto fit = fitline( tt, tf );
                        plotFitLine( ( lbl + " chirp" ).c_str(), tr, fit,
                                     Theme::withAlpha( Theme::text(), 0.75f ) );
                    }
                    if ( fft_ui_.overlay_growth ) {
                        const GrowthFit gf = growthFit( tr );
                        if ( gf.valid ) {
                            const std::vector<float> yfit = gf.curve( tt );
                            ImPlot::SetAxis( ImAxis_Y2 );
                            ImPlotSpec _s2 = _s;
                            _s2.LineWeight = 1.f;
                            _s2.LineColor = Theme::withAlpha( Theme::text(), 0.75f );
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

void TrackedPointsWindow::plotFftPeakFft( const std::vector<TrackedPoint>& points, const ImVec2& size ) {
    if ( ImPlot::BeginPlot( "##fft_pfft", size ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( fft_ui_.peakfft_follow, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, axisLabel( "Freq of peak drift", Unit::Kind::Frequency ).c_str(), xf );
        ImPlot::SetupAxis( ImAxis_Y1, "|Amp|", yf );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.2e" );
        if ( fft_ui_.db_mode == 1 )
            ImPlot::SetupAxisScale( ImAxis_Y1, ImPlotScale_Log10 );

        for ( int i = 0; i < (int)points.size(); ++i ) {
            const auto& tp = points[i];
            if ( !tp.enabled ) continue;
            const auto it = fft_ui_.cache.find( i );
            if ( it == fft_ui_.cache.end() ) continue;
            for ( const auto& tr : it->second.tracker.tracks ) {
                if ( !tr.alive ) continue;
                const auto pit = it->second.track_pkfft.find( tr.id );
                if ( pit == it->second.track_pkfft.end() || pit->second.empty() ) continue;
                std::vector<float> xs, ys;
                xs.reserve( pit->second.size() );
                ys.reserve( pit->second.size() );
                for ( const auto& [f, m] : pit->second ) { xs.push_back( f ); ys.push_back( m ); }
                const std::vector<float> disp = displayMag( ys, fft_ui_.db_mode );
                ImPlotSpec _s;
                _s.LineColor = trackColor( tr.id );
                ImPlot::PlotLine( ( it->second.point_name + " " + tr.label + " FFT" ).c_str(),
                                  xs.data(), disp.data(), (int)xs.size(), _s );
            }
        }
        breakFollowOnInteraction( fft_ui_.peakfft_follow );
        ImPlot::EndPlot();
    }
}

void TrackedPointsWindow::plotFftTrackSeries( const std::vector<TrackedPoint>& points, const ImVec2& size,
                                              const char* pid, const char* xlab, const char* ylab, AxisFollow& follow,
                                              std::deque<float> PointPeakTrack::* mem ) {
    if ( ImPlot::BeginPlot( pid, size ) ) {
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
            for ( const auto& tr : it->second.tracker.tracks ) {
                if ( !tr.alive ) continue;
                const std::vector<float> tv = toVec( tr.t );
                const std::vector<float> yv = toVec( tr.*mem );
                if ( tv.size() < 2 || yv.size() != tv.size() ) continue;
                ImPlotSpec _s; _s.LineColor = trackColor( tr.id );
                ImPlot::PlotLine( ( it->second.point_name + " " + tr.label ).c_str(),
                                  tv.data(), yv.data(), (int)tv.size(), _s );
            }
        }
        breakFollowOnInteraction( follow );
        ImPlot::EndPlot();
    }
}

void TrackedPointsWindow::plotFftSpacing( const std::vector<TrackedPoint>& points, const ImVec2& size ) {
    if ( ImPlot::BeginPlot( "##fft_spacing", size ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( fft_ui_.spacing_follow, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, axisLabel( "Time", Unit::Kind::Time ).c_str(), xf );
        ImPlot::SetupAxis( ImAxis_Y1, axisLabel( "\xce\x94""f", Unit::Kind::Frequency ).c_str(), yf );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3e" );

        const auto it = fft_ui_.cache.find( fft_ui_.space_point );
        if ( it != fft_ui_.cache.end() && fft_ui_.space_point < (int)points.size() &&
             points[fft_ui_.space_point].enabled ) {
            const PointPeakTrack* a = nullptr;
            const PointPeakTrack* b = nullptr;
            for ( const auto& tr : it->second.tracker.tracks ) {
                if ( tr.id == fft_ui_.space_a ) a = &tr;
                if ( tr.id == fft_ui_.space_b ) b = &tr;
            }
            if ( a && b && a != b && a->freq.size() >= 2 && b->freq.size() >= 2 ) {
                std::vector<float> ts, sp;
                trackSpacing( *a, *b, ts, sp );
                if ( sp.size() >= 2 ) {
                    ImPlotSpec _s;
                    _s.LineColor = Theme::withAlpha( Theme::text(), 0.9f );
                    _s.LineWeight = 1.6f;
                    ImPlot::PlotLine( "\xce\x94""f", ts.data(), sp.data(), (int)sp.size(), _s );
                }
            }
        }
        breakFollowOnInteraction( fft_ui_.spacing_follow );
        ImPlot::EndPlot();
    }
}

}

#endif
