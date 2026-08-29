#ifdef SFML_RENDER

#include "gui/windows/tracked_cuts_window.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <vector>
#include "imgui.h"
#include "implot.h"
#include "solver/solver.hpp"
#include "compute/host/fft.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/image_overlays.hpp"
#include "gui/windows/tracked_cuts.hpp"

namespace PHOENIX::Gui {

namespace {

// Whether the user is zooming/panning this frame (any plot). Used to switch a
// heatmap's axis from "follow newest data" to "manual zoom" on first contact.
bool userInteracting() {
    const auto& io = ImGui::GetIO();
    return io.MouseWheel != 0.f ||
           ImGui::IsMouseDragging( ImGuiMouseButton_Left ) ||
           ImGui::IsMouseDragging( ImGuiMouseButton_Right );
}

// Which recorded component deque a display selection reads, and whether |z|²
// is applied on top.
const std::deque<std::vector<float>>* srcFor( const TrackedCut& tc, bool& do_abs2 ) {
    do_abs2 = ( tc.display_comp == TrackedCut::DisplayComp::Abs2 );
    switch ( tc.display_comp ) {
        case TrackedCut::DisplayComp::Re:  return &tc.frames_re;
        case TrackedCut::DisplayComp::Im:  return &tc.frames_im;
        case TrackedCut::DisplayComp::Arg: return &tc.frames_arg;
        default: return &tc.frames_abs;
    }
}

// The slice of the recorded history a heatmap window covers.
struct CutView {
    int    n_frames = 0, frame_offset = 0, n_cols = 0;
    const std::deque<std::vector<float>>* src = nullptr;
    bool   do_abs2 = false;
};

CutView cutView( const TrackedCut& tc, int hist_window ) {
    CutView v;
    v.n_cols       = tc.slice_len;
    v.n_frames     = std::min( hist_window, (int)tc.times.size() );
    v.frame_offset = (int)tc.times.size() - v.n_frames;
    v.src          = srcFor( tc, v.do_abs2 );
    return v;
}

// Value of cut `v` at frame r, spatial index c.
float sampleAt( const CutView& v, int r, int c ) {
    const auto& row = ( *v.src )[v.frame_offset + r];
    const float val = ( c < (int)row.size() ) ? row[c] : 0.f;
    return v.do_abs2 ? val * val : val;
}

// Physical extent along the cut's spatial axis.
double cutLength( const GuiContext& ctx, const TrackedCut& tc ) {
    return (double)( tc.slice_axis == 0 ? ctx.system().p.L_y : ctx.system().p.L_x );
}

// Displayed value of one complex FFT bin under the selected filter. Log scale
// is sign-preserving so Re/Im (which can go negative) stay readable.
float fftFilterValue( TrackedCut::FftComponent comp, bool log_scale, const std::complex<float>& z ) {
    float v = 0.f;
    switch ( comp ) {
        case TrackedCut::FftComponent::Abs2: v = std::norm( z ); break;
        case TrackedCut::FftComponent::Re:   v = z.real();       break;
        case TrackedCut::FftComponent::Im:   v = z.imag();       break;
        default:                             v = std::abs( z );  break;
    }
    if ( log_scale )
        v = std::copysign( std::log10( 1.f + std::abs( v ) ), v );
    return v;
}

// Fill a display float buffer from a cached complex spectrum + filter.
void buildFftDisplay( const std::vector<std::complex<float>>& cmplx,
                      int rows, int cols, TrackedCut::FftComponent comp, bool log_scale,
                      std::vector<float>& out ) {
    out.resize( (size_t)rows * (size_t)cols );
    for ( size_t i = 0; i < out.size(); i++ )
        out[i] = fftFilterValue( comp, log_scale, cmplx[i] );
}

// Hann window coefficient for sample i of n (same window computeSpectrum uses).
inline float hannCoeff( int i, int n ) {
    return 0.5f * ( 1.f - std::cos( 2.f * 3.14159265358979f * (float)i / (float)( n - 1 ) ) );
}

// Shared heatmap renderer for the kymograph family (main, k-FFT, f-FFT):
// colormap scale + follow-aware plot + corner minimap. `follow` pins the axes
// to the current data window; off leaves the user's zoom/pan alone. `overlays`
// (optional) runs inside the plot, after the heatmap, for markers/lines. The
// caller supplies a per-plot ID scope (ImGui::PushID in the main window).
using HeatmapOverlays = std::function<void()>;
void renderHeatmap( const char* id, const char* xlab, const char* ylab,
                    const float* data, int rows, int cols,
                    double vmin, double vmax,
                    double x0, double x1, double y0, double y1,
                    ImPlotColormap cmap, float plot_h, float bar_w,
                    bool follow, bool show_minimap, bool& hovered,
                    const HeatmapOverlays& overlays = {} ) {
    ImPlot::PushColormap( cmap );
    ImPlot::ColormapScale( "##ks", vmin, vmax, ImVec2( bar_w, plot_h ) );
    ImGui::SameLine();

    double vp[4] = { x0, x1, y0, y1 };
    ImVec2 plot_pos, plot_size;
    if ( ImPlot::BeginPlot( id, ImVec2( -1.f, plot_h ) ) ) {
        ImPlot::SetupAxes( xlab, ylab );
        ImPlot::SetupAxisLimits( ImAxis_X1, x0, x1, follow ? ImPlotCond_Always : ImPlotCond_Once );
        ImPlot::SetupAxisLimits( ImAxis_Y1, y0, y1, follow ? ImPlotCond_Always : ImPlotCond_Once );
        ImPlot::PlotHeatmap( "##hm", data, rows, cols, vmin, vmax, nullptr,
                             ImPlotPoint( x0, y0 ), ImPlotPoint( x1, y1 ) );
        if ( overlays ) overlays();
        if ( ImPlot::IsPlotHovered() ) hovered = true;
        const auto lims   = ImPlot::GetPlotLimits();
        vp[0] = lims.X.Min; vp[1] = lims.X.Max; vp[2] = lims.Y.Min; vp[3] = lims.Y.Max;
        plot_pos  = ImPlot::GetPlotPos();
        plot_size = ImPlot::GetPlotSize();
        ImPlot::EndPlot();
    }
    ImPlot::PopColormap();

    if ( show_minimap )
        drawPlotMinimap( plot_pos, plot_size, data, rows, cols, vmin, vmax, cmap,
                         x0, x1, y0, y1, vp[0], vp[1], vp[2], vp[3] );
}

} // namespace

void TrackedCutsWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    auto& sys  = ctx.system();
    auto& cuts = ctx.tracked_cuts.cuts;
    int&  max_hist = ctx.tracked_cuts.max_hist;

    ImGui::SetNextWindowSize( ImVec2( 820, 640 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Kymograph##kymo", &open );

    // ---- Top controls ----
    if ( ImGui::Button( "Clear All##kymo_clr" ) )
        cuts.clear();
    ImGui::SameLine();
    {
        histWindowSlider( "##kymo_win", hist_window_, 10, max_hist );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 120.f );
        ImGui::InputInt( "Max##kymo_mxh", &max_hist, 64, 256 );
        max_hist = std::clamp( max_hist, 10, TrackedCut::kMaxHist );
    }
    ImGui::SameLine();
    {
        char fft_lbl[32];
        std::snprintf( fft_lbl, sizeof( fft_lbl ), "FFT: %.1fs", (double)fft_interval_s_ );
        ImGui::SetNextItemWidth( 130.f );
        ImGui::SliderFloat( "##kymo_fftiv", &fft_interval_s_, 0.1f, 10.0f, fft_lbl );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Minimum wall-clock interval between FFT recomputes\n"
                               "(FFT is CPU-only and can be expensive for large cuts)" );
    }
    ImGui::SameLine();
    if ( ImGui::Button( "Export CSV##kymo_exp" ) ) {
        for ( auto& tc : cuts ) {
            if ( !tc.enabled || tc.times.empty() ) continue;
            char fname[256];
            std::string safe = tc.label.substr( 0, 30 );
            for ( auto& ch : safe ) if ( ch == ' ' || ch == '|' || ch == '/' || ch == ':' ) ch = '_';
            std::snprintf( fname, sizeof( fname ), "kymo_%s_t%d.csv", safe.c_str(), (int)sys.p.t );
            FILE* f = std::fopen( fname, "w" );
            if ( !f ) continue;
            if ( tc.slice_len <= 0 ) { std::fclose( f ); continue; }
            const double dx = (double)( tc.slice_axis == 0 ? sys.p.L_y : sys.p.L_x ) / (double)tc.slice_len;
            const double x0 = -0.5 * (double)( tc.slice_axis == 0 ? sys.p.L_y : sys.p.L_x );
            std::fprintf( f, "time_ps" );
            for ( int c = 0; c < tc.slice_len; ++c )
                std::fprintf( f, ",%.6g", x0 + ( c + 0.5 ) * dx );
            std::fprintf( f, "\n" );
            const int n = (int)tc.times.size();
            for ( int r = 0; r < n; ++r ) {
                std::fprintf( f, "%g", (double)tc.times[r] );
                for ( int c = 0; c < tc.slice_len; ++c ) {
                    double v = ( r < (int)tc.frames_abs.size() && c < (int)tc.frames_abs[r].size() )
                               ? (double)tc.frames_abs[r][c] : 0.0;
                    std::fprintf( f, ",%g", v );
                }
                std::fprintf( f, "\n" );
            }
            std::fclose( f );
        }
    }
    if ( ImGui::IsItemHovered() )
        ImGui::SetTooltip( "Export each tracked cut to a CSV file (abs values, rows=time, cols=position)" );

    ImGui::Separator();

    if ( cuts.empty() ) {
        ImGui::TextDisabled( "No cuts tracked yet. In Line Cut mode, click 'Track' or right-click the plot." );
        endWindow();
        return;
    }

    // ---- Per-cut list ----
    int to_delete = -1;
    for ( int i = 0; i < (int)cuts.size(); ++i ) {
        auto& tc = cuts[i];
        ImGui::PushID( i );
        ImGui::Checkbox( "##kymo_en", &tc.enabled );
        ImGui::SameLine();
        ImGui::TextUnformatted( tc.label.c_str() );
        ImGui::SameLine();
        if ( ImGui::SmallButton( "x##kymo_del" ) ) to_delete = i;

        ImGui::Indent( 22.f );
        // Row A: source component + colormap + fixed range.
        static const char* comp_names[] = { "|z|", "|z|^2", "Re", "Im", "arg" };
        int comp_int = (int)tc.display_comp;
        ImGui::SetNextItemWidth( 72.f );
        if ( ImGui::BeginCombo( "##comp", comp_names[comp_int] ) ) {
            for ( int m = 0; m < 5; ++m ) {
                bool sel = ( comp_int == m );
                if ( ImGui::Selectable( comp_names[m], sel ) )
                    tc.display_comp = (TrackedCut::DisplayComp)m;
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 80.f );
        ctx.colormaps.combo( "##cmap", tc.colormap_idx );
        ImGui::SameLine();
        ImGui::Checkbox( "Fix range##fr", &tc.use_manual_range );
        if ( tc.use_manual_range ) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 90.f );
            ImGui::InputDouble( "##kymin", &tc.manual_min, 0.0, 0.0, "%.3e" );
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 90.f );
            ImGui::InputDouble( "##kymax", &tc.manual_max, 0.0, 0.0, "%.3e" );
        }
        // Row B: FFT windows + per-heatmap toggles, on their own line aligned
        // with row A's indent.
        ImGui::SetCursorPosY( ImGui::GetCursorPosY() + ImGui::GetTextLineHeightWithSpacing() );
        ImGui::SetCursorPosX( 22.f );
        ImGui::Checkbox( "k-FFT##sfft", &tc.show_spatial_fft );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Open the k-space kymograph: spatial Fourier transform of each\n"
                               "recorded frame, showing the cut's momentum/energy content vs time." );
        ImGui::SameLine();
        ImGui::Checkbox( "f-FFT##tfft", &tc.show_temporal_fft );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Open the spectrogram: temporal Fourier transform of each column,\n"
                               "showing the oscillation spectrum at every position along the cut." );
        ImGui::SameLine();
        ImGui::Checkbox( "Auto-Axes##kymo_auto", &tc.main_follow );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Auto-fit the main heatmap axes to the newest data.\n"
                               "Off lets you zoom/pan freely (any scroll/drag also switches it off)." );
        ImGui::SameLine();
        ImGui::Checkbox( "Mini##kymo_mini", &tc.main_minimap );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Corner minimap on this cut's main heatmap" );
        ImGui::SameLine();
        ImGui::Checkbox( "Track##kymo_track", &tc.main_track );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Draw the position of the maximum displayed value per frame\n"
                               "as a line over the main heatmap" );
        ImGui::SameLine();
        ImGui::Checkbox( "Now##kymo_now", &tc.main_now );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Draw a cursor line at the current simulation time" );
        ImGui::Unindent( 22.f );
        ImGui::PopID();
    }
    if ( to_delete >= 0 )
        cuts.erase( cuts.begin() + to_delete );

    ImGui::Separator();

    // Count active cuts so we can distribute available height
    int n_active = 0;
    for ( const auto& tc : cuts )
        if ( tc.enabled && !tc.times.empty() ) ++n_active;
    if ( n_active == 0 ) { endWindow(); return; }

    const float avail_h = ImGui::GetContentRegionAvail().y;
    const float plot_h  = std::max( 100.f, avail_h / (float)n_active - 6.f );
    const float bar_w   = 55.f;

    // Any interaction with a cut's main heatmap last frame turns that cut's
    // auto-axes off.
    for ( auto& tc : cuts ) {
        if ( tc.main_follow && tc.main_hovered && userInteracting() ) tc.main_follow = false;
        tc.main_hovered = false;
    }

    // ---- Main heatmaps ----
    for ( int i = 0; i < (int)cuts.size(); ++i ) {
        auto& tc = cuts[i];
        if ( !tc.enabled || tc.times.empty() ) continue;
        ImGui::PushID( 0x1000 + i );

        const CutView v = cutView( tc, hist_window_ );
        if ( v.n_frames >= 1 ) {
            std::vector<float> flat( (size_t)v.n_frames * (size_t)v.n_cols, 0.f );
            for ( int r = 0; r < v.n_frames; ++r )
                for ( int c = 0; c < v.n_cols; ++c )
                    flat[(size_t)r * (size_t)v.n_cols + c] = sampleAt( v, r, c );

            double vmin = tc.use_manual_range ? tc.manual_min
                : (double)*std::min_element( flat.begin(), flat.end() );
            double vmax = tc.use_manual_range ? tc.manual_max
                : (double)*std::max_element( flat.begin(), flat.end() );
            if ( vmax - vmin < 1e-30 ) vmax = vmin + 1e-30;

            const double phys_len = cutLength( ctx, tc );
            const double x_min    = -0.5 * phys_len;
            const double x_max    =  0.5 * phys_len;
            const double t_lo     = (double)tc.times[v.frame_offset];
            const double t_hi     = (double)tc.times[v.frame_offset + v.n_frames - 1];
            const double cur_t    = (double)sys.p.t;

            // Max-value position track: argmax of the displayed component per frame.
            std::vector<float> track_x, track_y;
            if ( tc.main_track && v.n_frames >= 2 ) {
                track_x.resize( (size_t)v.n_frames );
                track_y.resize( (size_t)v.n_frames );
                for ( int r = 0; r < v.n_frames; ++r ) {
                    int   best = 0;
                    float bestv = flat[(size_t)r * (size_t)v.n_cols];
                    for ( int c = 1; c < v.n_cols; ++c ) {
                        const float val = flat[(size_t)r * (size_t)v.n_cols + c];
                        if ( val > bestv ) { bestv = val; best = c; }
                    }
                    track_x[r] = (float)( x_min + ( (double)best + 0.5 ) * phys_len / (double)v.n_cols );
                    track_y[r] = (float)tc.times[v.frame_offset + r];
                }
            }
            HeatmapOverlays overlays;
            if ( tc.main_track || tc.main_now ) {
                overlays = [&]() {
                    if ( tc.main_now && cur_t >= t_lo && cur_t <= t_hi ) {
                        const double now_d = cur_t;
                        ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 0.2f, 0.2f, 0.8f ); _s.LineWeight = 1.2f;
                        _s.Flags = ImPlotInfLinesFlags_Horizontal;
                        ImPlot::PlotInfLines( "##now_line", &now_d, 1, _s );
                    }
                    if ( tc.main_track && track_x.size() >= 2 ) {
                        ImPlotSpec _s; _s.LineColor = ImVec4( 0.2f, 1.f, 1.f, 0.95f ); _s.LineWeight = 2.f;
                        ImPlot::PlotLine( "##max_track", track_x.data(), track_y.data(), (int)track_x.size(), _s );
                    }
                };
            }

            const int cmap_id = ctx.colormaps.implotColormap( tc.colormap_idx );
            const ImPlotColormap cmap = ( cmap_id >= 0 ) ? static_cast<ImPlotColormap>( cmap_id ) : ImPlotColormap_Viridis;
            const char* xlab = ( tc.slice_axis == 0 ) ? "y (um)" : "x (um)";

            char plot_id[64];
            std::snprintf( plot_id, sizeof( plot_id ), "##kymo_%d", i );
            renderHeatmap( plot_id, xlab, "Time (ps)", flat.data(), v.n_frames, v.n_cols,
                           vmin, vmax, x_min, x_max, t_lo, t_hi, cmap, plot_h, bar_w,
                           tc.main_follow, tc.main_minimap, tc.main_hovered, overlays );
        }

        ImGui::PopID();
    }

    endWindow();
}

void TrackedCutsWindow::renderFftWindow( GuiContext& ctx, int cut_idx, bool spatial ) {
    if ( cut_idx < 0 || cut_idx >= (int)ctx.tracked_cuts.cuts.size() ) return;
    auto& tc = ctx.tracked_cuts.cuts[cut_idx];

    // The FFT toggles double as the window-open flags: closing the window (X)
    // clears the toggle, which drops the dispatch-table entry next frame.
    bool& open_flag = spatial ? tc.show_spatial_fft : tc.show_temporal_fft;
    if ( !open_flag || tc.times.empty() ) return;

    const std::string id = kymoFftWindowId( cut_idx, spatial );
    ImGui::SetNextWindowSize( ImVec2( 520, 380 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, id.c_str(), &open_flag ) ) {
        endWindow();
        return;
    }

    const CutView v = cutView( tc, hist_window_ );
    const double phys_len = cutLength( ctx, tc );
    const int cmap_id = ctx.colormaps.implotColormap( tc.colormap_idx );
    const ImPlotColormap cmap = ( cmap_id >= 0 ) ? static_cast<ImPlotColormap>( cmap_id ) : ImPlotColormap_Viridis;
    const float plot_h = std::max( 120.f, ImGui::GetContentRegionAvail().y );
    const float bar_w  = 55.f;

    // Per-FFT display filters + view state.
    bool&                  follow  = spatial ? tc.sfft_follow  : tc.tfft_follow;
    bool&                  minimap = spatial ? tc.sfft_minimap : tc.tfft_minimap;
    bool&                  hovered = spatial ? tc.sfft_hovered : tc.tfft_hovered;
    TrackedCut::FftComponent& comp = spatial ? tc.sfft_comp : tc.tfft_comp;
    bool&                  log     = spatial ? tc.sfft_log    : tc.tfft_log;

    // What this window does, in one line.
    ImGui::TextDisabled( "%s", spatial
        ? "k-FFT (k-space): spatial Fourier transform of each recorded frame \xe2\x86\x92 "
          "the cut's momentum/energy content evolving over time."
        : "f-FFT (spectrogram): temporal Fourier transform of each column \xe2\x86\x92 "
          "the oscillation spectrum at every position along the cut." );
    ImGui::Separator();

    // Controls row: Auto-Axes | Minimap | component | Log
    {
        const bool was = follow;
        if ( was ) ImGui::PushStyleColor( ImGuiCol_Button, ImVec4( 0.2f, 0.6f, 0.2f, 0.9f ) );
        if ( ImGui::Button( "Auto-Axes##fft_auto" ) ) follow = !follow;
        if ( was ) ImGui::PopStyleColor();
        attachTooltip( "Auto-fit the axes to the newest data; off leaves zoom/pan free." );
        ImGui::SameLine();
        ImGui::Checkbox( "Minimap##fft_mini", &minimap );
        ImGui::SameLine();
        static const char* comp_names[] = { "|F|", "|F|\xc2\xb2", "Re", "Im" };
        int comp_int = (int)comp;
        ImGui::SetNextItemWidth( 55.f );
        if ( ImGui::BeginCombo( "##fft_comp", comp_names[comp_int] ) ) {
            for ( int m = 0; m < 4; ++m ) {
                const bool sel = ( comp_int == m );
                if ( ImGui::Selectable( comp_names[m], sel ) ) comp = (TrackedCut::FftComponent)m;
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        attachTooltip( "Spectrum component to display:\n"
                       "  |F|   magnitude spectrum\n"
                       "  |F|\xc2\xb2  power spectrum\n"
                       "  Re    real part of the complex FFT (signed)\n"
                       "  Im    imaginary part of the complex FFT (signed)" );
        ImGui::SameLine();
        ImGui::Checkbox( "Log##fft_log", &log );
        attachTooltip( "Log-scale the displayed values (sign-preserving)." );
    }
    ImGui::Separator();

    if ( v.n_frames < 1 ) { endWindow(); return; }

    if ( follow && hovered && userInteracting() ) follow = false;
    hovered = false;

    char plot_id[64];

    if ( spatial ) {
        // ---- k-space kymograph (spatial FFT per frame) ----
        if ( v.n_cols < 4 ) {
            ImGui::TextDisabled( "Cut too short for a spatial FFT." );
            endWindow();
            return;
        }
        const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
        const float elapsed_s = std::chrono::duration<float>( now - tc.sfft_last_time ).count();
        const bool data_changed = ( tc.sfft_cache_offset != v.frame_offset ||
                                    tc.sfft_cache_n     != v.n_frames );
        if ( tc.sfft_cmplx.empty() || data_changed || elapsed_s >= fft_interval_s_ ) {
            int N_sfft = 1;
            while ( N_sfft < v.n_cols ) N_sfft <<= 1;
            const int half_s = N_sfft / 2 + 1;
            tc.sfft_half_s = half_s;
            tc.sfft_cmplx.assign( (size_t)v.n_frames * (size_t)half_s, std::complex<float>{ 0.f, 0.f } );
            for ( int r = 0; r < v.n_frames; ++r ) {
                std::vector<std::complex<float>> buf( N_sfft, { 0.f, 0.f } );
                for ( int c = 0; c < v.n_cols; ++c )
                    buf[c] = { sampleAt( v, r, c ) * hannCoeff( c, v.n_cols ), 0.f };
                PHOENIX::Compute::Host::FFT::transform_1d( buf.data(), N_sfft, PHOENIX::Compute::Host::FFT::Direction::forward );
                for ( int k = 0; k < half_s; ++k )
                    tc.sfft_cmplx[(size_t)r * (size_t)half_s + k] = buf[k] / (float)v.n_cols;
            }
            tc.sfft_k_max = ( 2.0 * 3.14159265358979 / phys_len ) * (double)( half_s - 1 );
            tc.sfft_last_time    = now;
            tc.sfft_cache_offset = v.frame_offset;
            tc.sfft_cache_n      = v.n_frames;
        }

        std::vector<float> disp;
        buildFftDisplay( tc.sfft_cmplx, v.n_frames, tc.sfft_half_s, comp, log, disp );
        const double vmin = (double)*std::min_element( disp.begin(), disp.end() );
        double       vmax = (double)*std::max_element( disp.begin(), disp.end() );
        if ( vmax - vmin < 1e-30 ) vmax = vmin + 1e-30;

        const double t_lo = (double)tc.times[v.frame_offset];
        const double t_hi = (double)tc.times[v.frame_offset + v.n_frames - 1];
        std::snprintf( plot_id, sizeof( plot_id ), "##sfft_%d", cut_idx );
        renderHeatmap( plot_id, "k (1/um)", "Time (ps)",
                       disp.data(), v.n_frames, tc.sfft_half_s,
                       vmin, vmax, 0.0, tc.sfft_k_max, t_lo, t_hi,
                       cmap, plot_h, bar_w, follow, minimap, hovered );
    } else {
        // ---- temporal spectrogram (per-column FFT across time) ----
        if ( v.n_frames < 4 ) {
            ImGui::TextDisabled( "Not enough frames for a temporal FFT." );
            endWindow();
            return;
        }
        const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
        const float elapsed_s = std::chrono::duration<float>( now - tc.tfft_last_time ).count();
        const bool data_changed = ( tc.tfft_cache_offset != v.frame_offset ||
                                    tc.tfft_cache_n     != v.n_frames );
        if ( tc.tfft_cmplx.empty() || data_changed || elapsed_s >= fft_interval_s_ ) {
            const float mean_dt = ( v.n_frames >= 2 )
                ? ( tc.times[v.frame_offset + v.n_frames - 1] - tc.times[v.frame_offset] ) / (float)( v.n_frames - 1 )
                : 1.f;

            int N_tfft = 1;
            while ( N_tfft < v.n_frames ) N_tfft <<= 1;
            const int half_t = N_tfft / 2 + 1;
            tc.tfft_half_t = half_t;
            tc.tfft_n_cols = v.n_cols;
            tc.tfft_cmplx.assign( (size_t)half_t * (size_t)v.n_cols, std::complex<float>{ 0.f, 0.f } );
            for ( int c = 0; c < v.n_cols; ++c ) {
                std::vector<std::complex<float>> buf( N_tfft, { 0.f, 0.f } );
                for ( int r = 0; r < v.n_frames; ++r )
                    buf[r] = { sampleAt( v, r, c ) * hannCoeff( r, v.n_frames ), 0.f };
                PHOENIX::Compute::Host::FFT::transform_1d( buf.data(), N_tfft, PHOENIX::Compute::Host::FFT::Direction::forward );
                for ( int k = 0; k < half_t; ++k )
                    tc.tfft_cmplx[(size_t)k * (size_t)v.n_cols + c] = buf[k] / (float)v.n_frames;
            }
            tc.tfft_f_max = ( mean_dt > 0.f )
                ? (double)( half_t - 1 ) / ( (double)N_tfft * (double)mean_dt )
                : 1.0;
            tc.tfft_last_time    = now;
            tc.tfft_cache_offset = v.frame_offset;
            tc.tfft_cache_n      = v.n_frames;
        }

        std::vector<float> disp;
        buildFftDisplay( tc.tfft_cmplx, tc.tfft_half_t, tc.tfft_n_cols, comp, log, disp );
        const double vmin = (double)*std::min_element( disp.begin(), disp.end() );
        double       vmax = (double)*std::max_element( disp.begin(), disp.end() );
        if ( vmax - vmin < 1e-30 ) vmax = vmin + 1e-30;

        const double x_min = -0.5 * phys_len;
        const double x_max =  0.5 * phys_len;
        const char*  xlab  = ( tc.slice_axis == 0 ) ? "y (um)" : "x (um)";
        std::snprintf( plot_id, sizeof( plot_id ), "##tfft_%d", cut_idx );
        renderHeatmap( plot_id, xlab, "Freq (1/ps)",
                       disp.data(), tc.tfft_half_t, tc.tfft_n_cols,
                       vmin, vmax, x_min, x_max, 0.0, tc.tfft_f_max,
                       cmap, plot_h, bar_w, follow, minimap, hovered );
    }

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
