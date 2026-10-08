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
#include "gui/windows/tracked_points.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Analysis;

namespace {

// The FFT input series for one component of a point's trailing window.
struct InputSlice {
    std::vector<float> re, im;
    bool complex_input = false;
};

InputSlice compSlice( const TrackedPoint& tp, int n, unsigned bit ) {
    InputSlice s;
    switch ( bit ) {
        case CompAbs2:
            s.re = lastN( tp.values_abs, n );
            for ( auto& x : s.re ) x *= x;
            break;
        case CompRe:
            s.re = lastN( tp.values_re, n );
            break;
        case CompIm:
            s.re = lastN( tp.values_im, n );
            break;
        case CompArg:
            s.re = lastN( tp.values_arg, n );
            break;
        case CompZ:
            s.re = lastN( tp.values_re, n );
            s.im = lastN( tp.values_im, n );
            s.complex_input = true;
            break;
        default: // CompAbs
            s.re = lastN( tp.values_abs, n );
            break;
    }
    return s;
}

// Full-history mean sample spacing (keeps the frequency axis stable regardless
// of the window slider).
float meanDt( const TrackedPoint& tp ) {
    if ( tp.times.size() >= 2 )
        return ( tp.times.back() - tp.times.front() ) / (float)( (int)tp.times.size() - 1 );
    return 0.f;
}

// "Psi+ (111,190)" short name for a point.
std::string pointLabel( GuiContext& ctx, const TrackedPoint& tp ) {
    const std::string& mat = ctx.matrices.validIndex( tp.matrix_idx )
                                 ? ctx.matrices[tp.matrix_idx].label
                                 : std::string( "?" );
    char buf[64];
    std::snprintf( buf, sizeof( buf ), "%s(%d,%d)", mat.c_str(), tp.col, tp.row );
    return buf;
}

// CompBits bit -> index into standardComponents().
int compIndex( unsigned bit ) {
    int idx = 0;
    unsigned b = bit;
    while ( b > 1 ) { b >>= 1; ++idx; }
    return std::clamp( idx, 0, 5 );
}

// Display transform for the Linear / Log / dB selector. Linear and Log pass
// the linear magnitude through (Log uses ImPlot's native Log10 axis); dB maps
// to 20·log10(mag / max) floored at −120 dB.
std::vector<float> displayMag( const std::vector<float>& mag, int db_mode ) {
    if ( db_mode != 2 ) return mag;
    std::vector<float> out( mag.size() );
    float mx = 0.f;
    for ( float m : mag ) mx = std::max( mx, m );
    constexpr float kFloor = -120.f;
    for ( size_t k = 0; k < mag.size(); ++k )
        out[k] = ( mx > 0.f && mag[k] > 0.f )
            ? std::max( 20.f * std::log10( mag[k] / mx ), kFloor )
            : kFloor;
    return out;
}

// dB value of one magnitude relative to the same line maximum (annotation y).
float toDb( float mag, float line_max ) {
    constexpr float kFloor = -120.f;
    return ( line_max > 0.f && mag > 0.f )
        ? std::max( 20.f * std::log10( mag / line_max ), kFloor )
        : kFloor;
}

// Track line colour: rotates the hue by the golden angle per track id so the
// tracks of one point stay distinguishable (independent of the point's colour).
ImVec4 trackColor( int id ) {
    const float h = std::fmod( (float)id * 0.6180339887f, 1.0f );
    float r = 1.f, g = 1.f, b = 1.f;
    ImGui::ColorConvertHSVtoRGB( h, 0.85f, 1.f, r, g, b );
    return ImVec4( r, g, b, 1.f );
}

// Is some alive track of `tp` already following a peak near `freq` (within tol)?
bool isTracking( const TrackedPoint& tp, float freq, float tol ) {
    for ( const auto& tr : tp.peak_tracks )
        if ( tr.alive && std::fabs( tr.last_freq - freq ) <= tol ) return true;
    return false;
}

// Linear-fit overlay for one track (chirp): draw slope·t+intercept over its span.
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

// Deque -> contiguous vector (std::deque has no data()).
template <typename T>
std::vector<T> toVec( const std::deque<T>& dq ) {
    return std::vector<T>( dq.begin(), dq.end() );
}

} // namespace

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

    // --- collapsed control groups (bubble toolbar) ---------------------------
    // The FFT popout is an analysis viewer with tall groups, so a clicked bubble
    // opens its group as a small detached, draggable panel that stays open while
    // the user reads the spectra.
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

    // Per-graph CSV export: one button per visible graph row, exporting exactly
    // the current contents of that graph.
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

    // Plot controls: per-subplot autoscale (for the sub-plots that are shown)
    // plus the recompute cadence. Purely view controls — grouped apart from the
    // Spectrum display toggles.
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
        // Recompute cadence on the same row, keeping the Plot card one row tall
        // like the other toolbar cards.
        ImGui::SameLine();
        (void)fftCadenceRow( "##tevfft_rate", fft_ui_.cadence );
    };

    // Sliding window for the spectra — how many samples the FFT runs over.
    // "Window: All" means the full recorded history, up to the buffer cap.
    auto body_buffer = [&]() {
        int& max_hist = ctx.tracked_points.max_hist;
        HistoryWindowControl h{ hist_window_, max_hist };
        const int old_max = max_hist;
        // Fixed slider width keeps the Buffer card compact (uniform toolbar row).
        if ( historyWindowRow( "##tevfft_win", h, 220.f ) ) {
            hist_window_ = h.window;
            // Propagate the cap to the store so the backend keeps that many.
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
    ImGui::Separator();

    // Recompute gate, same FftCadence protocol as the Kymograph.
    bool data_changed = ( (int)points.size() != fft_ui_.n_points_seen );
    for ( int i = 0; i < (int)points.size() && !data_changed; ++i ) {
        const auto& tp = points[i];
        if ( !tp.enabled || tp.times.size() < 2 ) continue;
        const int fft_w = std::min( hist_window_, (int)tp.times.size() );
        const int off   = (int)tp.times.size() - fft_w;
        const auto it   = fft_ui_.cache.find( i );
        if ( it == fft_ui_.cache.end() ||
             it->second.win_offset != off || it->second.win_n != fft_w ||
             it->second.mask_seen != tp.fft_mask ) {
            data_changed = true;
            break;
        }
    }
    if ( fftCadenceDue( fft_ui_.cadence, fft_ui_.last_time,
                        fft_ui_.cache.empty() || data_changed ) )
        rebuildFftSpectra( ctx );

    if ( fft_ui_.band_lo >= fft_ui_.band_hi )
        std::swap( fft_ui_.band_lo, fft_ui_.band_hi );

    // Sub-plots (rows shown by their toggles; X is NOT linked across rows:
    // rows 1 and 3 are frequency axes of different scale, row 2 is time).
    const int   n_rows = 1 + ( fft_ui_.show_peak_track ? 1 : 0 )
                           + ( fft_ui_.show_peak_track_fft ? 1 : 0 )
                           + ( fft_ui_.show_fwhm    ? 1 : 0 )
                           + ( fft_ui_.show_relpow  ? 1 : 0 )
                           + ( fft_ui_.show_spacing ? 1 : 0 );
    const float avail_h = ImGui::GetContentRegionAvail().y;
    // The stack height is user-draggable via the splitter below; clamped so the
    // tabs keep at least ~8 % of the window.
    const float max_sub = std::max( 120.f, avail_h * 0.92f );
    fft_ui_.subplot_h   = std::clamp( fft_ui_.subplot_h, 100.f, max_sub );
    const float sub_h   = fft_ui_.subplot_h;

    if ( ImPlot::BeginSubplots( "##tevfft_sub", n_rows, 1, ImVec2( -1.f, sub_h ) ) ) {
        // Row 1: spectrum
        if ( ImPlot::BeginPlot( "##fft_spec", ImVec2( -1.f, 0 ) ) ) {
            ImPlotAxisFlags xf = 0, yf = 0;
            applyAxisFollow( fft_ui_.fft_follow, xf, yf );
            ImPlot::SetupAxis( ImAxis_X1, "Frequency (1/ps)", xf );
            ImPlot::SetupAxis( ImAxis_Y1, "|Amplitude|", yf );
            ImPlot::SetupAxisFormat( ImAxis_Y1, "%.2e" );
            if ( fft_ui_.db_mode == 1 )
                ImPlot::SetupAxisScale( ImAxis_Y1, ImPlotScale_Log10 );

            // Band shading first (behind the data), then the drag lines.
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

                // Primary line's maximum drives its own dB scale (and the peak
                // annotations); secondary components use their own maxima.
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

        // Row 2: peak track — one line per activated peak (frequency vs time),
        // fractional per track, with amp on Y2 and optional chirp/growth fits.
        if ( fft_ui_.show_peak_track ) {
            if ( ImPlot::BeginPlot( "##fft_ptrack", ImVec2( -1.f, 0 ) ) ) {
                ImPlotAxisFlags xf = 0, yf = 0;
                applyAxisFollow( fft_ui_.peak_follow, xf, yf );
                ImPlot::SetupAxis( ImAxis_X1, "Time (ps)", xf );
                ImPlot::SetupAxis( ImAxis_Y1, ( fft_ui_.peak_track_mode == 1 )
                    ? "Peak freq (1/ps)  \xc2\xb7  colour = amplitude" : "Peak freq (1/ps)", yf );
                ImPlot::SetupAxisFormat( ImAxis_Y1, "%.4e" );

                if ( fft_ui_.peak_track_mode == 1 ) {
                    // Scatter (loose): every detected peak, coloured by amplitude,
                    // no association — the whole energy landscape.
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
                    // Mapped: one line per activated peak, amp on Y2, optional fits.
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

        // Row 3: FFT of each activated peak's frequency drift.
        if ( fft_ui_.show_peak_track_fft ) {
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

        // Optional analytical rows: FWHM (line narrowing) and relative-power share.
        auto plotDequeRow = [&]( const char* pid, const char* xlab, const char* ylab,
                                 AxisFollow& follow,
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
        };
        if ( fft_ui_.show_fwhm )
            plotDequeRow( "##fft_fwhm", "Time (ps)", "FWHM (1/ps)", fft_ui_.fwhm_follow,
                          &TrackedPoint::PeakTrack::fwhm );
        if ( fft_ui_.show_relpow )
            plotDequeRow( "##fft_relpow", "Time (ps)", "rel. power", fft_ui_.relpow_follow,
                          &TrackedPoint::PeakTrack::rel_power );

        // Optional mode-spacing row: |f_a - f_b| vs t for two activated tracks of
        // a chosen point (a beat-note / mode-splitting readout).
        if ( fft_ui_.show_spacing ) {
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
        ImPlot::EndSubplots();
    }

    // Splitter: drag the line to resize the graphs vs the tabs.
    (void)draggableSplitterV( "##tevfft_split", fft_ui_.subplot_h, 100.f, max_sub );

    ImGui::Separator();

    tabBar( ctx, "##tevfft_tabs", fftTabs( ctx ) );

    endWindow();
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

std::vector<SpectralPeak> TrackedPointsWindow::pointPeaks( int idx ) const {
    const auto it = fft_ui_.cache.find( idx );
    if ( it == fft_ui_.cache.end() || it->second.comps.empty() )
        return {};
    // Analysis always runs on the linear magnitudes of the primary spectrum.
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
                    // Each track carries its own fwhm / rel_power history.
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

    // --- collapsed control group (bubble toolbar) ----------------------------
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
            fft_ui_.cache.clear();      // cached spectra refer to the cleared window
            fft_ui_.n_points_seen = -1; // force a recompute next cadence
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

    // Δf of the top two peaks — what identifies a beat note / mode splitting.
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
                    if ( tracked_state ) { // activate
                        if ( !times_ok ) { /* no time to seed */ }
                        else /* cap reached → addPeakTrack returns false silently */ {
                            (void)addPeakTrack( tp, p );
                        }
                    } else { // deactivate: drop the alive track following this peak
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

void TrackedPointsWindow::renderCursorTab( GuiContext& ctx ) {
    ImGui::TextDisabled( "Drag the gold cursor and (when enabled) the two band lines on the spectrum." );
    ImGui::Separator();

    if ( ImGui::BeginTable( "##cur_tbl", 7,
            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
            ImGuiTableFlags_ScrollX ) ) {
        ImGui::TableSetupScrollFreeze( 0, 1 );
        ImGui::TableSetupColumn( "Point" );
        ImGui::TableSetupColumn( "|F| @ f" );
        ImGui::TableSetupColumn( "\xcf\x86 @ f" );
        ImGui::TableSetupColumn( "band \xe2\x88\x91|F|\xc2\xb2" );
        ImGui::TableSetupColumn( "band frac" );
        ImGui::TableSetupColumn( "centroid (1/ps)" );
        ImGui::TableSetupColumn( "\xe2\x88\x91|F|\xc2\xb2" );
        ImGui::TableHeadersRow();

        for ( const auto& [i, c] : fft_ui_.cache ) {
            const int n = (int)c.freq.size();

            // Interpolated magnitude + phase at the cursor frequency (from the
            // cached complex bins — no re-FFT).
            bool ok = false;
            float mag = 0.f, phase = 0.f;
            if ( n >= 2 && (int)c.bins.size() == n &&
                 fft_ui_.cursor_f >= c.freq.front() && fft_ui_.cursor_f <= c.freq.back() ) {
                int k = 0;
                while ( k + 1 < n && c.freq[k + 1] < fft_ui_.cursor_f ) ++k;
                const double t = ( fft_ui_.cursor_f - c.freq[k] ) / ( c.freq[k + 1] - c.freq[k] );
                const std::complex<double> z =
                    std::complex<double>( c.bins[k] ) * ( 1.0 - t )
                    + std::complex<double>( c.bins[k + 1] ) * t;
                mag   = (float)( std::abs( z ) / (double)c.win_n );
                phase = (float)std::arg( z );
                ok = true;
            }

            // Band power + total power from the same bins.
            double band_pow = 0.0, total_pow = 0.0;
            for ( int k = 0; k < n; ++k ) {
                const double p = std::norm( c.bins[k] ) / (double)( c.win_n * c.win_n );
                total_pow += p;
                if ( c.freq[k] >= fft_ui_.band_lo && c.freq[k] <= fft_ui_.band_hi )
                    band_pow += p;
            }

            // Spectral centroid: Σ f·mag² / Σ mag².
            double num = 0.0, den = 0.0;
            for ( int k = 0; k < n; ++k ) {
                const double m = std::abs( c.bins[k] ) / (double)c.win_n;
                num += c.freq[k] * m * m;
                den += m * m;
            }

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 );
            ImGui::PushStyleColor( ImGuiCol_Text, c.col );
            ImGui::TextUnformatted( c.point_name.c_str() );
            ImGui::PopStyleColor();
            ImGui::TableSetColumnIndex( 1 );
            if ( ok ) ImGui::Text( "%.3e", (double)mag ); else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 2 );
            if ( ok ) ImGui::Text( "%.3f", (double)phase ); else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 3 ); ImGui::Text( "%.3e", band_pow );
            ImGui::TableSetColumnIndex( 4 );
            if ( total_pow > 0.0 ) ImGui::Text( "%.3f", band_pow / total_pow ); else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 5 );
            if ( den > 0.0 ) ImGui::Text( "%.4f", num / den ); else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 6 ); ImGui::Text( "%.3e", total_pow );
        }
        ImGui::EndTable();
    }
    ImGui::Separator();

    // Exports through exportDir and the shared writeCsvFile.
    const std::string dir = exportDir( ctx.system(), ExportKind::Csv );
    ImGui::TextDisabled( "Export to: %s", dir.c_str() );

    auto fmt = []( double v, const char* spec ) {
        char b[48];
        std::snprintf( b, sizeof( b ), spec, v );
        return std::string( b );
    };

    if ( ghostButton( ICON_DOWNLOAD "  Export FFT CSV##tevfft_expfft" ) && !fft_ui_.cache.empty() ) {
        std::vector<std::string> header{ "freq_1ps" };
        for ( const auto& [i, c] : fft_ui_.cache ) {
            header.push_back( c.point_name + "_mag" );
            header.push_back( c.point_name + "_phase" );
        }
        const size_t n = fft_ui_.cache.begin()->second.freq.size();
        std::vector<std::vector<std::string>> rows;
        rows.reserve( n );
        for ( size_t k = 0; k < n; ++k ) {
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
        const std::string fname = uniqueExportPath( dir,
            exportFileName( "Time Evolution FFT", "fft", ctx.system().p.t, "fft", "csv" ) );
        last_export_age_ = 0.f;
        last_export_ = writeCsvFile( fname, header, rows ) ? ( "Saved: " + fname )
                                                          : ( "ERROR: could not write " + fname );
    }
    attachTooltip( "Write freq, per-point magnitude and phase to CSV (primary FFT component)" );
    ImGui::SameLine();
    if ( ghostButton( ICON_DOWNLOAD "  Export peaks CSV##tevfft_exppk" ) ) {
        const std::vector<std::string> header{ "point", "freq_1ps", "amplitude",
                                               "fwhm_1ps", "q", "rel_power" };
        std::vector<std::vector<std::string>> rows;
        for ( const auto& [i, c] : fft_ui_.cache ) {
            for ( const auto& p : pointPeaks( i ) )
                rows.push_back( { c.point_name,
                                  fmt( (double)p.freq, "%.6g" ), fmt( (double)p.amplitude, "%.6g" ),
                                  fmt( (double)p.fwhm, "%.6g" ), fmt( (double)p.q, "%.6g" ),
                                  fmt( (double)p.rel_power, "%.6g" ) } );
        }
        const std::string fname = uniqueExportPath( dir,
            exportFileName( "Time Evolution FFT", "peaks", ctx.system().p.t, "peaks", "csv" ) );
        last_export_age_ = 0.f;
        last_export_ = writeCsvFile( fname, header, rows ) ? ( "Saved: " + fname )
                                                          : ( "ERROR: could not write " + fname );
    }
    attachTooltip( "Write the peak characterisation table to CSV" );
    ImGui::SameLine();
    if ( ghostButton( ICON_DOWNLOAD "  Export peak tracks CSV##tevfft_exptrk" ) ) {
        const std::vector<std::string> header{ "point", "track", "t", "freq_1ps",
                                               "amplitude", "fwhm_1ps", "q", "rel_power",
                                               "gap", "chirp_1ps", "growth_1ps", "onset_ps" };
        std::vector<std::vector<std::string>> rows;
        auto& pts = ctx.tracked_points.points;
        for ( int i = 0; i < (int)pts.size(); ++i ) {
            auto& tp = pts[i];
            if ( !tp.enabled ) continue;
            const auto it = fft_ui_.cache.find( i );
            const std::string pn = ( it != fft_ui_.cache.end() ) ? it->second.point_name : "?";
            for ( const auto& tr : tp.peak_tracks ) {
                if ( !tr.alive ) continue;
                const auto tv = toVec( tr.t );
                const auto fv = toVec( tr.freq );
                const auto av = toVec( tr.amp );
                const auto hw = toVec( tr.fwhm );
                const auto qv = toVec( tr.q );
                const auto rv = toVec( tr.rel_power );
                const auto cf    = fitline( tv, fv );
                const float chirp = cf.valid ? cf.slope : std::numeric_limits<float>::quiet_NaN();
                const float growth = growthRate( tv, av );
                const float onset  = firstOnset( tv, av, fft_ui_.onset_frac );
                for ( size_t k = 0; k < tv.size(); ++k )
                    rows.push_back( { pn, tr.label,
                                      fmt( (double)tv[k], "%.6g" ), fmt( (double)fv[k], "%.6g" ),
                                      fmt( (double)av[k], "%.6g" ), fmt( (double)hw[k], "%.6g" ),
                                      fmt( (double)qv[k], "%.6g" ), fmt( (double)rv[k], "%.6g" ),
                                      std::to_string( tr.gap ),
                                      fmt( (double)chirp, "%.6g" ),
                                      fmt( (double)growth, "%.6g" ),
                                      fmt( (double)onset, "%.6g" ) } );
            }
        }
        const std::string fname = uniqueExportPath( dir,
            exportFileName( "Time Evolution FFT", "peak_tracks", ctx.system().p.t, "tracks", "csv" ) );
        last_export_age_ = 0.f;
        last_export_ = writeCsvFile( fname, header, rows ) ? ( "Saved: " + fname )
                                                          : ( "ERROR: could not write " + fname );
    }
    attachTooltip( "Write every activated peak's tracked (t, freq, amp, fwhm, q, rel-power)\n"
                   "series plus per-track chirp, growth rate and onset time to CSV" );

    exportStatusLine( last_export_, last_export_age_ );
}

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

    // Mode-spacing point + track selectors.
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
        // Ensure the two ids are present and distinct (combo may hold a stale id).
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

void TrackedPointsWindow::rebuildFftSpectra( GuiContext& ctx ) {
    auto& points = ctx.tracked_points.points;
    fft_ui_.cache.clear();
    fft_ui_.n_points_seen = (int)points.size();

    for ( int i = 0; i < (int)points.size(); ++i ) {
        auto& tp = points[i]; // mutates the peak track below
        if ( !tp.enabled ) continue;
        const int fft_w = std::min( hist_window_, (int)tp.times.size() );
        if ( fft_w < 2 ) continue;
        const int   off     = (int)tp.times.size() - fft_w;
        const float mean_dt = meanDt( tp );
        if ( mean_dt <= 0.f ) continue;

        std::vector<float> wfn_buf;
        const float* wfn_ptr = nullptr;
        if ( apply_smoothing_ ) {
            buildWindowFn( wfn_buf, fft_w, window_fn_type_, window_fn_sigma_, window_fn_power_ );
            wfn_ptr = wfn_buf.data();
        }

        FftUI::Cache c;
        c.win_offset = off;
        c.win_n      = fft_w;
        c.mask_seen  = tp.fft_mask;
        c.col        = tp.color;
        c.is_complex = tp.is_complex;
        c.point_name = pointLabel( ctx, tp );

        // Primary = highest-priority enabled component; keep its complex bins
        // for the phase / band-power readouts. The rest are magnitude-only.
        bool primary_done = false;
        for ( int b = 0; b < 6; ++b ) {
            const unsigned bit = 1u << b;
            if ( !( tp.fft_mask & bit ) ) continue;
            const InputSlice s = compSlice( tp, fft_w, bit );
            std::vector<float> ffreq;
            std::vector<std::complex<float>> bins;
            if ( s.complex_input )
                computeComplexSpectrumBins( s.re.data(), s.im.data(), (int)s.re.size(),
                                            mean_dt, ffreq, bins, wfn_ptr );
            else
                computeSpectrumBins( s.re.data(), (int)s.re.size(), mean_dt, ffreq, bins, wfn_ptr );
            if ( bins.empty() ) continue;
            std::vector<float> mag( bins.size() );
            for ( size_t k = 0; k < bins.size(); ++k ) mag[k] = std::abs( bins[k] ) / (float)fft_w;
            if ( !primary_done ) {
                c.freq = ffreq;
                c.bins = bins;
                primary_done = true;
            }
            c.comps.push_back( { bit, { std::move( ffreq ), std::move( mag ) } } );
        }
        if ( c.comps.empty() ) continue;

        // Multi-peak tracking: follow every activated (alive) track forward by
        // frequency continuity. Only appended when the series actually advanced
        // (per track), so a paused solver does not fill the deques with
        // duplicates. The association tolerance is seeded from the resolution.
        const float df = ( c.freq.size() >= 2 ) ? ( c.freq[1] - c.freq[0] ) : 1.f;
        if ( fft_ui_.track_tolerance <= 0.f )
            fft_ui_.track_tolerance = 2.5f * df;

        const auto peaks = analyzeSpectralPeaks( c.freq, c.comps[0].second.second,
                                                 fft_ui_.peak_threshold, fft_ui_.max_peaks );
        // Track continuation runs even when no peak is detected this frame, so an
        // expired mode is eventually dropped (gap counting) rather than frozen.
        if ( !tp.peak_tracks.empty() ) {
            // Continuous (alive, not dropped) tracks form the matching pool.
            std::vector<int> elig;
            std::vector<float> last_freq;
            std::vector<int>   gaps;
            for ( int k = 0; k < (int)tp.peak_tracks.size(); ++k ) {
                auto& tr = tp.peak_tracks[k];
                if ( tr.alive && !tr.dropped ) {
                    elig.push_back( k );
                    last_freq.push_back( tr.last_freq );
                    gaps.push_back( tr.gap );
                }
            }
            const auto assign = matchPeakTracks( peaks, last_freq, gaps,
                                                 fft_ui_.track_tolerance, fft_ui_.max_gap );
            for ( size_t e = 0; e < elig.size(); ++e ) {
                auto& tr = tp.peak_tracks[elig[e]];
                const int  pk       = assign[e];
                const bool advanced = tr.t.empty() || tr.t.back() != tp.times.back();
                if ( pk >= 0 ) {
                    tr.last_freq = peaks[pk].freq;
                    tr.gap       = 0;
                    if ( advanced ) {
                        tr.t.push_back( tp.times.back() );
                        tr.freq.push_back( peaks[pk].freq );
                        tr.amp.push_back( peaks[pk].amplitude );
                        tr.fwhm.push_back( peaks[pk].fwhm );
                        tr.q.push_back( peaks[pk].q );
                        tr.rel_power.push_back( peaks[pk].rel_power );
                    }
                } else if ( advanced ) {
                    if ( ++tr.gap >= fft_ui_.max_gap ) tr.dropped = true;
                }
            }
            const size_t cap = (size_t)std::max( 10, ctx.tracked_points.max_hist );
            for ( auto& tr : tp.peak_tracks ) {
                trimFront( tr.t, cap ); trimFront( tr.freq, cap ); trimFront( tr.amp, cap );
                trimFront( tr.fwhm, cap ); trimFront( tr.q, cap ); trimFront( tr.rel_power, cap );
            }
        }

        // Auto-track new peaks: when enabled, activate any detected peak that is
        // not already followed by an alive track (within the tolerance), strongest
        // first, up to the per-point cap. The tolerance check is what keeps a
        // paused solver / stationary window from re-creating tracks every frame.
        if ( fft_ui_.auto_track_new && !tp.times.empty() ) {
            const float tol = ( fft_ui_.track_tolerance > 0.f )
                ? fft_ui_.track_tolerance : 2.5f * df;
            for ( const auto& p : peaks ) {
                if ( (int)tp.peak_tracks.size() >= TrackedPoint::kMaxTracks ) break;
                bool followed = false;
                for ( const auto& tr : tp.peak_tracks )
                    if ( tr.alive && std::fabs( tr.last_freq - p.freq ) <= tol ) {
                        followed = true;
                        break;
                    }
                if ( !followed ) (void)addPeakTrack( tp, p );
            }
        }

        // Loose (unmapped) peak dump: record every detected peak once per new
        // sample time so the Scatter track mode can show the whole energy
        // landscape without any association.
        if ( ( fft_ui_.peak_track_mode == 1 || fft_ui_.show_peak_track )
             && !tp.times.empty() && !peaks.empty() ) {
            const bool advanced = tp.scat_t.empty() || tp.scat_t.back() != tp.times.back();
            if ( advanced ) {
                for ( const auto& pk : peaks ) {
                    tp.scat_t.push_back( tp.times.back() );
                    tp.scat_freq.push_back( pk.freq );
                    tp.scat_amp.push_back( pk.amplitude );
                    tp.scat_fwhm.push_back( pk.fwhm );
                    tp.scat_q.push_back( pk.q );
                    tp.scat_rel_power.push_back( pk.rel_power );
                }
                const size_t cap = (size_t)std::max( 10, ctx.tracked_points.max_hist );
                trimFront( tp.scat_t, cap ); trimFront( tp.scat_freq, cap );
                trimFront( tp.scat_amp, cap ); trimFront( tp.scat_fwhm, cap );
                trimFront( tp.scat_q, cap ); trimFront( tp.scat_rel_power, cap );
            }
        }

        // Per-track FFT of each activated peak's frequency drift: exposes slow
        // modulation of the oscillation frequency. Mean-subtracted — the DC term
        // of a peak-frequency series is huge and would swamp everything. Windowed
        // with the same window function when "Apply Smoothing" is on.
        c.track_pkfft.clear();
        for ( const auto& tr : tp.peak_tracks ) {
            if ( !tr.alive || tr.freq.size() < 4 ) continue;
            const int n = (int)tr.freq.size();
            std::vector<float> y( tr.freq.begin(), tr.freq.end() );
            const float mean = std::accumulate( y.begin(), y.end(), 0.f ) / (float)n;
            for ( auto& v : y ) v -= mean;
            std::vector<float> pw;
            const float* pwin = nullptr;
            if ( apply_smoothing_ ) {
                buildWindowFn( pw, n, window_fn_type_, window_fn_sigma_, window_fn_power_ );
                pwin = pw.data();
            }
            const float peak_dt = ( tr.t.size() >= 2 )
                ? ( tr.t.back() - tr.t.front() ) / (float)( (int)tr.t.size() - 1 ) : 0.f;
            if ( peak_dt <= 0.f ) continue;
            std::vector<float> pfreq;
            std::vector<std::complex<float>> pbins;
            computeSpectrumBins( y.data(), n, peak_dt, pfreq, pbins, pwin );
            std::vector<std::pair<float, float>> out( pfreq.size() );
            for ( size_t k = 0; k < pfreq.size(); ++k )
                out[k] = { pfreq[k], std::abs( pbins[k] ) / (float)n };
            c.track_pkfft[tr.id] = std::move( out );
        }

        fft_ui_.cache[i] = std::move( c );
    }
}

void TrackedPointsWindow::renderWindowFnPanel() {
    ImGui::Separator();
    static const char* kWinTypeNames[] = { "Gaussian", "Hann", "Blackman", "Flat" };

    // --- collapsed control group (bubble toolbar) ----------------------------
    auto body_windowfn = [&]() {
        // Controls row: type | sigma (Gaussian only) | power (Gaussian only) | Apply buttons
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

    // Preview plot: only the window function shape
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

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
