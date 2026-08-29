#ifdef SFML_RENDER

#include "gui/windows/tracked_points_window.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#include "implot.h"
#include "solver/solver.hpp"
#include "analysis/spectrum.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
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
// of the window slider, same as the pre-refactor code).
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

    // ---- Controls row ----
    {
        const char* db_names[] = { "Linear", "Log", "dB" };
        ImGui::SetNextItemWidth( 110.f );
        ImGui::Combo( "##tevfft_db", &fft_ui_.db_mode, db_names, 3 );
        attachTooltip( "Amplitude scale: linear, log10, or dB re: the line's own maximum" );
        ImGui::SameLine();
        ImGui::Checkbox( "Peaks##tevfft_pks", &fft_ui_.show_peaks );
        attachTooltip( "Annotate the detected peaks on the spectrum" );
        ImGui::SameLine();
        ImGui::Checkbox( "Peak track##tevfft_trk", &fft_ui_.show_peak_track );
        attachTooltip( "Plot the dominant peak frequency over time \xe2\x80\x94 a short-time\n"
                       "Fourier readout: the spectrum is already computed over the trailing\n"
                       "window, so recording its dominant peak is nearly free" );
        ImGui::SameLine();
        if ( fft_ui_.show_peak_track ) {
            ImGui::Checkbox( "Amp##tevfft_amp", &fft_ui_.show_amplitude );
            attachTooltip( "Show the dominant peak amplitude on the secondary Y axis" );
            ImGui::SameLine();
        }
        ImGui::Checkbox( "Peak FFT##tevfft_pfft", &fft_ui_.show_peak_track_fft );
        attachTooltip( "FFT of the peak-frequency track: slow modulation of the\n"
                       "oscillation frequency (needs a few tracked peak samples)" );
        ImGui::SameLine();
        ImGui::Checkbox( "Band##tevfft_band", &fft_ui_.show_band );
        attachTooltip( "Drag the two band lines on the spectrum; the Cursor tab\n"
                       "reports the integrated band power per point" );
    }
    // ---- Per-subplot autoscale (only the sub-plots that are shown) ----
    {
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
    }
    // FFT recompute cadence on its own line.
    (void)fftCadenceRow( "##tevfft_rate", fft_ui_.cadence );
    // Sliding window for the spectra — how many samples the FFT runs over.
    // "Window: All" means the full recorded history, up to the buffer cap.
    {
        int& max_hist = ctx.tracked_points.max_hist;
        HistoryWindowControl h{ hist_window_, max_hist };
        const int old_max = max_hist;
        if ( historyWindowRow( "##tevfft_win", h, TrackedPoint::kMaxHist ) ) {
            hist_window_ = h.window;
            max_hist     = h.max;
            if ( h.max < old_max )
                trimHistoryLocked( ctx, h.max );
        }
    }
    ImGui::Separator();

    // ---- Recompute gate (same FftCadence protocol as the Kymograph) ----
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

    // ---- Sub-plots (rows shown by their toggles; X is NOT linked across rows:
    // rows 1 and 3 are frequency axes of different scale, row 2 is time) ----
    const int   n_rows = 1 + ( fft_ui_.show_peak_track ? 1 : 0 )
                           + ( fft_ui_.show_peak_track_fft ? 1 : 0 );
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

        // Row 2: peak track (dominant peak frequency vs time).
        if ( fft_ui_.show_peak_track ) {
            if ( ImPlot::BeginPlot( "##fft_ptrack", ImVec2( -1.f, 0 ) ) ) {
                ImPlotAxisFlags xf = 0, yf = 0;
                applyAxisFollow( fft_ui_.peak_follow, xf, yf );
                ImPlot::SetupAxis( ImAxis_X1, "Time (ps)", xf );
                ImPlot::SetupAxis( ImAxis_Y1, "Peak freq (1/ps)", yf );
                ImPlot::SetupAxisFormat( ImAxis_Y1, "%.4e" );
                if ( fft_ui_.show_amplitude )
                    ImPlot::SetupAxis( ImAxis_Y2, "Peak amplitude" );

                for ( int i = 0; i < (int)points.size(); ++i ) {
                    const auto& tp = points[i];
                    if ( !tp.enabled || tp.peak_freq.size() < 2 ) continue;
                    const auto it = fft_ui_.cache.find( i );
                    if ( it == fft_ui_.cache.end() ) continue;
                    // std::deque has no data() — copy to contiguous arrays
                    // (the track is small, a few hundred samples max).
                    const std::vector<float> tt( tp.peak_t.begin(), tp.peak_t.end() );
                    const std::vector<float> tf( tp.peak_freq.begin(), tp.peak_freq.end() );
                    ImPlotSpec _s;
                    _s.LineColor = ImVec4( tp.color.x, tp.color.y, tp.color.z, 0.9f );
                    ImPlot::PlotLine( it->second.point_name.c_str(),
                                      tt.data(), tf.data(), (int)tf.size(), _s );
                    if ( fft_ui_.show_amplitude ) {
                        const std::vector<float> ta( tp.peak_amp.begin(), tp.peak_amp.end() );
                        ImPlot::SetAxis( ImAxis_Y2 );
                        ImPlotSpec _s2 = _s;
                        _s2.LineColor = ImVec4( tp.color.x, tp.color.y, tp.color.z, 0.35f );
                        ImPlot::PlotLine( ( it->second.point_name + " amp" ).c_str(),
                                          tt.data(), ta.data(), (int)ta.size(), _s2 );
                        ImPlot::SetAxis( ImAxis_Y1 );
                    }
                }
                breakFollowOnInteraction( fft_ui_.peak_follow );
                ImPlot::EndPlot();
            }
        }

        // Row 3: FFT of the peak track.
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
                    if ( it == fft_ui_.cache.end() || it->second.pkfft.empty() ) continue;
                    std::vector<float> xs, ys;
                    xs.reserve( it->second.pkfft.size() );
                    ys.reserve( it->second.pkfft.size() );
                    for ( const auto& [f, m] : it->second.pkfft ) { xs.push_back( f ); ys.push_back( m ); }
                    const std::vector<float> disp = displayMag( ys, fft_ui_.db_mode );
                    ImPlotSpec _s;
                    _s.LineColor = ImVec4( tp.color.x, tp.color.y, tp.color.z, 0.9f );
                    ImPlot::PlotLine( ( it->second.point_name + " FFT" ).c_str(),
                                      xs.data(), disp.data(), (int)xs.size(), _s );
                }
                breakFollowOnInteraction( fft_ui_.peakfft_follow );
                ImPlot::EndPlot();
            }
        }
        ImPlot::EndSubplots();
    }

    // ---- Splitter: drag the line to resize the graphs vs the tabs ----
    ImGui::InvisibleButton( "##tevfft_split", ImVec2( -1.f, 6.f ) );
    if ( ImGui::IsItemActive() )
        fft_ui_.subplot_h += ImGui::GetIO().MouseDelta.y;
    if ( ImGui::IsItemHovered() )
        ImGui::SetMouseCursor( ImGuiMouseCursor_ResizeNS );
    {
        const ImVec2 sp_min = ImGui::GetItemRectMin();
        const ImVec2 sp_max = ImGui::GetItemRectMax();
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2( sp_min.x, sp_min.y + 3.f ), ImVec2( sp_max.x, sp_min.y + 3.f ),
            ImGui::GetColorU32( ImGuiCol_Separator ), 1.f );
    }

    ImGui::Separator();

    // ---- Tabs: Peaks | Cursor | Window ----
    if ( ImGui::BeginTabBar( "##tevfft_tabs" ) ) {
        if ( ImGui::BeginTabItem( "Peaks" ) ) {
            renderPeaksTab( ctx );
            ImGui::EndTabItem();
        }
        if ( ImGui::BeginTabItem( "Cursor" ) ) {
            renderCursorTab( ctx );
            ImGui::EndTabItem();
        }
        if ( ImGui::BeginTabItem( "Window" ) ) {
            renderWindowFnPanel();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }

    endWindow();
}

std::vector<SpectralPeak> TrackedPointsWindow::pointPeaks( int idx ) const {
    const auto it = fft_ui_.cache.find( idx );
    if ( it == fft_ui_.cache.end() || it->second.comps.empty() )
        return {};
    // Analysis always runs on the linear magnitudes of the primary spectrum.
    return analyzeSpectralPeaks( it->second.freq, it->second.comps[0].second.second,
                                 fft_ui_.peak_threshold, fft_ui_.max_peaks );
}

void TrackedPointsWindow::renderPeaksTab( GuiContext& ctx ) {
    ImGui::SetNextItemWidth( 180.f );
    dragOrEditFloat( "Threshold##pk_thr", &fft_ui_.peak_threshold, 0.f, 0.01f, 0.5f, "%.2f" );
    fft_ui_.peak_threshold = std::clamp( fft_ui_.peak_threshold, 0.01f, 0.5f );
    attachTooltip( "Peak detection threshold, relative to the spectrum maximum" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 60.f );
    dragOrEditInt( "Max##pk_mx", &fft_ui_.max_peaks, 0.f, 1, 32 );
    fft_ui_.max_peaks = std::clamp( fft_ui_.max_peaks, 1, 32 );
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

    if ( ImGui::BeginTable( "##pk_tbl", 6,
            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
            ImGuiTableFlags_ScrollX ) ) {
        ImGui::TableSetupScrollFreeze( 0, 1 );
        ImGui::TableSetupColumn( "Point" );
        ImGui::TableSetupColumn( "Freq (1/ps)" );
        ImGui::TableSetupColumn( "|Amp|" );
        ImGui::TableSetupColumn( "FWHM (1/ps)" );
        ImGui::TableSetupColumn( "Q" );
        ImGui::TableSetupColumn( "rel. power" );
        ImGui::TableHeadersRow();
        for ( const auto& [i, c] : fft_ui_.cache ) {
            const auto peaks = pointPeaks( i );
            for ( const auto& p : peaks ) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                ImGui::PushStyleColor( ImGuiCol_Text, c.col );
                ImGui::TextUnformatted( c.point_name.c_str() );
                ImGui::PopStyleColor();
                ImGui::TableSetColumnIndex( 1 ); ImGui::Text( "%.5f", (double)p.freq );
                ImGui::TableSetColumnIndex( 2 ); ImGui::Text( "%.3e", (double)p.amplitude );
                ImGui::TableSetColumnIndex( 3 ); ImGui::Text( "%.3e", (double)p.fwhm );
                ImGui::TableSetColumnIndex( 4 ); ImGui::Text( "%.2f", (double)p.q );
                ImGui::TableSetColumnIndex( 5 ); ImGui::Text( "%.2f", (double)p.rel_power );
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

    // ---- Exports (through subplan 10's exportDir) ----
    const std::string dir = exportDir( ctx.system(), ExportKind::Csv );
    ImGui::TextDisabled( "Export to: %s", dir.c_str() );
    if ( ImGui::Button( "Export FFT CSV##tevfft_expfft" ) && !fft_ui_.cache.empty() ) {
        const std::string fname = dir + "/" + exportFileName( "Time Evolution FFT", "fft",
                                                              ctx.system().p.t, "fft", "csv" );
        FILE* f = std::fopen( fname.c_str(), "w" );
        if ( f ) {
            std::fprintf( f, "freq_1ps" );
            for ( const auto& [i, c] : fft_ui_.cache )
                std::fprintf( f, ",%s_mag,%s_phase", c.point_name.c_str(), c.point_name.c_str() );
            std::fprintf( f, "\n" );
            const size_t n = fft_ui_.cache.begin()->second.freq.size();
            for ( size_t k = 0; k < n; ++k ) {
                std::fprintf( f, "%.6g", (double)fft_ui_.cache.begin()->second.freq[k] );
                for ( const auto& [i, c] : fft_ui_.cache ) {
                    if ( k < c.freq.size() && k < c.bins.size() ) {
                        const auto& z = c.bins[k];
                        std::fprintf( f, ",%.6g,%.6g",
                                      (double)( std::abs( z ) / (double)c.win_n ),
                                      (double)std::arg( z ) );
                    } else {
                        std::fprintf( f, ",," );
                    }
                }
                std::fprintf( f, "\n" );
            }
            std::fclose( f );
        }
    }
    attachTooltip( "Write freq, per-point magnitude and phase to CSV (primary FFT component)" );
    ImGui::SameLine();
    if ( ImGui::Button( "Export peaks CSV##tevfft_exppk" ) ) {
        const std::string fname = dir + "/" + exportFileName( "Time Evolution FFT", "peaks",
                                                              ctx.system().p.t, "peaks", "csv" );
        FILE* f = std::fopen( fname.c_str(), "w" );
        if ( f ) {
            std::fprintf( f, "point,freq_1ps,amplitude,fwhm_1ps,q,rel_power\n" );
            for ( const auto& [i, c] : fft_ui_.cache ) {
                for ( const auto& p : pointPeaks( i ) )
                    std::fprintf( f, "%s,%.6g,%.6g,%.6g,%.6g,%.6g\n",
                                  c.point_name.c_str(), (double)p.freq, (double)p.amplitude,
                                  (double)p.fwhm, (double)p.q, (double)p.rel_power );
            }
            std::fclose( f );
        }
    }
    attachTooltip( "Write the peak characterisation table to CSV" );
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

        // Dominant-peak track — only when the series actually advanced, so a
        // paused solver does not fill the deque with duplicates.
        const auto pk0 = analyzeSpectralPeaks( c.freq, c.comps[0].second.second, 0.f, 1 );
        if ( !pk0.empty() && ( tp.peak_t.empty() || tp.peak_t.back() != tp.times.back() ) ) {
            tp.peak_t.push_back( tp.times.back() );
            tp.peak_freq.push_back( pk0[0].freq );
            tp.peak_amp.push_back( pk0[0].amplitude );
            const size_t cap = (size_t)std::max( 10, ctx.tracked_points.max_hist );
            trimFront( tp.peak_t, cap );
            trimFront( tp.peak_freq, cap );
            trimFront( tp.peak_amp, cap );
        }

        // FFT of the peak-frequency track: exposes slow modulation of the
        // oscillation frequency. Mean-subtracted — the DC term of a
        // peak-frequency series is huge and would swamp everything.
        if ( tp.peak_freq.size() >= 4 ) {
            const int n = (int)tp.peak_freq.size();
            std::vector<float> y( tp.peak_freq.begin(), tp.peak_freq.end() );
            const float mean = std::accumulate( y.begin(), y.end(), 0.f ) / (float)n;
            for ( auto& v : y ) v -= mean;
            std::vector<float> pw;
            const float* pwin = nullptr;
            if ( apply_smoothing_ ) {
                buildWindowFn( pw, n, window_fn_type_, window_fn_sigma_, window_fn_power_ );
                pwin = pw.data();
            }
            const float peak_dt = ( tp.peak_t.size() >= 2 )
                ? ( tp.peak_t.back() - tp.peak_t.front() ) / (float)( (int)tp.peak_t.size() - 1 )
                : 0.f;
            if ( peak_dt > 0.f ) {
                std::vector<float> pfreq;
                std::vector<std::complex<float>> pbins;
                computeSpectrumBins( y.data(), n, peak_dt, pfreq, pbins, pwin );
                c.pkfft.resize( pfreq.size() );
                for ( size_t k = 0; k < pfreq.size(); ++k )
                    c.pkfft[k] = { pfreq[k], std::abs( pbins[k] ) / (float)n };
            }
        }

        fft_ui_.cache[i] = std::move( c );
    }
}

void TrackedPointsWindow::renderWindowFnPanel() {
    ImGui::Separator();
    static const char* kWinTypeNames[] = { "Gaussian", "Hann", "Blackman", "Flat" };

    // Controls row: type | sigma (Gaussian only) | power (Gaussian only) | Apply buttons
    ImGui::SetNextItemWidth( 110.f );
    ImGui::Combo( "##tev_wftype", &window_fn_type_, kWinTypeNames, 4 );
    attachTooltip( "Window function shape" );
    if ( window_fn_type_ == 0 ) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 130.f );
        ImGui::SliderFloat( "##tev_wfsig", &window_fn_sigma_, 0.05f, 0.99f, "\xcf\x83=%.2f" );
        attachTooltip( "Gaussian width as fraction of half-window (0.4 = standard)" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 55.f );
        ImGui::InputInt( "##tev_wfpow", &window_fn_power_, 0, 0 );
        window_fn_power_ = std::clamp( window_fn_power_, 1, 20 );
        attachTooltip( "Super-Gaussian order N: exp(-(x\xc2\xb2/\xcf\x83\xc2\xb2)^N)\nN=1: standard Gaussian  N\xe2\x89\xab" "1: flat-top" );
    }
    ImGui::SameLine();
    {
        const bool on = apply_smoothing_;
        if ( on ) ImGui::PushStyleColor( ImGuiCol_Button, ImVec4( 0.2f, 0.7f, 0.3f, 0.9f ) );
        if ( ImGui::Button( "Apply Smoothing##tev_wfapp" ) ) apply_smoothing_ = !apply_smoothing_;
        if ( on ) ImGui::PopStyleColor();
        attachTooltip( "Apply this window function to the data before computing the FFT" );
    }
    ImGui::SameLine();
    {
        const bool on = smooth_preview_;
        if ( on ) ImGui::PushStyleColor( ImGuiCol_Button, ImVec4( 0.2f, 0.5f, 0.8f, 0.9f ) );
        if ( ImGui::Button( "Apply to Preview##tev_wfprev" ) ) smooth_preview_ = !smooth_preview_;
        if ( on ) ImGui::PopStyleColor();
        attachTooltip( "Also multiply the time-series plots by the window function\n"
                       "(affects the Time Evolution window's main plot)" );
    }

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
