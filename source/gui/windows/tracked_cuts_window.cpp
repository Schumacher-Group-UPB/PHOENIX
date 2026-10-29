#ifdef SFML_RENDER

#include "gui/windows/tracked_cuts_window.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>
#include "imgui.h"
#include "implot.h"
#include "solver/solver.hpp"
#include "analysis/kymograph.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/image_overlays.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/render/panel_export.hpp"
#include "gui/windows/tracked_cuts.hpp"

namespace PHOENIX::Gui {

namespace {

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

// Frame-major display buffer (rows=n_frames, cols=n_cols) for the shared FFTs.
std::vector<float> cutFlat( const CutView& v ) {
    std::vector<float> flat( (size_t)v.n_frames * (size_t)v.n_cols, 0.f );
    for ( int r = 0; r < v.n_frames; ++r )
        for ( int c = 0; c < v.n_cols; ++c )
            flat[(size_t)r * (size_t)v.n_cols + c] = sampleAt( v, r, c );
    return flat;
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

// Shared heatmap renderer for the kymograph family (main, k-FFT, f-FFT):
// colormap scale + follow-aware plot + corner minimap. `follow` pins each axis
// (independently) to the current data window via AutoFit; a per-axis zoom/pan
// clears that axis's flag inside breakFollowOnInteraction, so the user can
// hold e.g. a frequency band while time keeps scrolling. `overlays` (optional)
// runs inside the plot, after the heatmap, for markers/lines. The caller
// supplies a per-plot ID scope (ImGui::PushID in the main window).
using HeatmapOverlays = std::function<void()>;
void renderHeatmap( const char* id, const char* xlab, const char* ylab,
                    const float* data, int rows, int cols,
                    double vmin, double vmax,
                    double x0, double x1, double y0, double y1,
                    ImPlotColormap cmap, float plot_h, float bar_w,
                    AxisFollow& follow, bool show_minimap,
                    const HeatmapOverlays& overlays = {} ) {
    ImPlot::PushColormap( cmap );
    ImPlot::ColormapScale( "##ks", vmin, vmax, ImVec2( bar_w, plot_h ) );
    ImGui::SameLine();

    double vp[4] = { x0, x1, y0, y1 };
    ImVec2 plot_pos, plot_size;
    if ( ImPlot::BeginPlot( id, ImVec2( -1.f, plot_h ) ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( follow, xf, yf );
        ImPlot::SetupAxes( xlab, ylab, xf, yf );
        // Seed the initial view once; following is AutoFit (per-axis), manual
        // zoom is left alone (ImPlotCond_Once only applies on first render).
        ImPlot::SetupAxisLimits( ImAxis_X1, x0, x1, ImPlotCond_Once );
        ImPlot::SetupAxisLimits( ImAxis_Y1, y0, y1, ImPlotCond_Once );
        ImPlot::PlotHeatmap( "##hm", data, rows, cols, vmin, vmax, nullptr,
                             ImPlotPoint( x0, y0 ), ImPlotPoint( x1, y1 ) );
        if ( overlays ) overlays();
        breakFollowOnInteraction( follow );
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

    // Seed freshly created cuts' FFT cadences from the window default. The
    // FftCadence struct default (0.5 s) is the fallback for cuts created
    // elsewhere; once seeded, the per-popout controls own the values.
    for ( auto& tc : cuts )
        if ( !tc.cadence_seeded ) {
            tc.sfft_cadence.interval_s = tc.tfft_cadence.interval_s = fft_interval_s_;
            tc.cadence_seeded = true;
        }

    ImGui::SetNextWindowSize( ImVec2( 820, 640 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Kymograph##kymo", &open );

    // --- group bodies (shared by the bubble/card toolbar) -------------------
    auto body_history = [&]() {
        HistoryWindowControl h{ hist_window_, max_hist };
        if ( historyWindowRow( "##kymo_win", h ) ) {
            hist_window_ = h.window;
            // Propagate the cap to the store so the backend keeps that many.
            ctx.tracked_cuts.setMaxHist( ctx, h.max );
        }
        // Retained-buffer memory readout: the bytes stored across all cuts plus
        // the frame count of the reference cut against its per-series cap
        // (drop-oldest FIFO, so a series never exceeds `max_hist`).
        // Each frame stores slice_len floats per component, so the footprint is
        // O(cuts), not O(cuts x frames).
        size_t bytes = 0, frames_used = 0;
        for ( const auto& tc : cuts ) {
            const size_t frames = tc.times.size();
            bytes += frames * sizeof( float );                                  // times
            bytes += frames * (size_t)std::max( 0, tc.slice_len ) * 4 * sizeof( float ); // abs/re/im/arg
            if ( frames_used == 0 && frames > 0 ) frames_used = frames;
        }
        ImGui::TextDisabled( "%s", bufferMemoryText( frames_used, bytes, max_hist ).c_str() );
    };

    auto body_fft = [&]() {
        (void)inlineFloat( "Default FFT rate", "##kymo_fftiv", &fft_interval_s_, 190.f, "%.1fs" );
        fft_interval_s_ = std::clamp( fft_interval_s_, 0.1f, 10.f );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Default interval between FFT recomputes, seeded into every\n"
                               "newly tracked cut. Each FFT popout has its own rate control;\n"
                               "the transform is always recomputed immediately when the\n"
                               "displayed window changes." );
        ImGui::SameLine();
        if ( ghostButton( "Apply to all##kymo_fft_all" ) )
            for ( auto& tc : cuts ) {
                tc.sfft_cadence.interval_s = fft_interval_s_;
                tc.tfft_cadence.interval_s = fft_interval_s_;
            }
        attachTooltip( "Write this rate into the k-FFT and f-FFT of every existing cut" );
    };

    auto body_export = [&]() {
        if ( ghostButton( ICON_DOWNLOAD "  Export CSV##kymo_exp" ) ) {
            const std::string dir = exportDir( sys, ExportKind::Csv );
            auto fmt = []( double v, const char* spec ) {
                char b[48];
                std::snprintf( b, sizeof( b ), spec, v );
                return std::string( b );
            };
            int written = 0, failed = 0;
            for ( auto& tc : cuts ) {
                if ( !tc.enabled || tc.times.empty() ) continue;
                if ( tc.slice_len <= 0 ) continue;
                const double dx = (double)( tc.slice_axis == 0 ? sys.p.L_y : sys.p.L_x ) / (double)tc.slice_len;
                const double x0 = -0.5 * (double)( tc.slice_axis == 0 ? sys.p.L_y : sys.p.L_x );

                std::vector<std::string> header{ "time_ps" };
                for ( int c = 0; c < tc.slice_len; ++c )
                    header.push_back( fmt( x0 + ( c + 0.5 ) * dx, "%.6g" ) );

                const int n = (int)tc.times.size();
                bool do_abs2 = false;
                const auto* frames = srcFor( tc, do_abs2 );
                std::vector<std::vector<std::string>> rows;
                rows.reserve( (size_t)n );
                const std::vector<float> empty_frame; ///< fallback if a component deque lags times
                for ( int r = 0; r < n; ++r ) {
                    std::vector<std::string> row{ fmt( (double)tc.times[r], "%g" ) };
                    const auto& fr = ( r < (int)frames->size() ) ? ( *frames )[(size_t)r] : empty_frame;
                    for ( int c = 0; c < tc.slice_len; ++c ) {
                        float v = ( c < (int)fr.size() ) ? fr[(size_t)c] : 0.f;
                        if ( do_abs2 ) v *= v;
                        row.push_back( fmt( (double)v, "%g" ) );
                    }
                    rows.push_back( std::move( row ) );
                }

                const std::string path = uniqueExportPath( dir,
                    exportFileName( "Kymograph", tc.label, (double)sys.p.t, "cut", "csv" ) );
                if ( writeCsvFile( path, header, rows ) ) ++written; else ++failed;
            }
            last_export_age_ = 0.f;
            if ( failed > 0 )
                last_export_ = "ERROR: could not write " + std::to_string( failed ) +
                               " of " + std::to_string( written + failed ) + " cut CSV(s)";
            else if ( written > 0 )
                last_export_ = "Saved " + std::to_string( written ) + " cut CSV(s) to " + dir;
            else
                last_export_ = "No tracked cut to export";
        }
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Export each tracked cut to a CSV file (selected component, rows=time, cols=position)" );
        ImGui::SameLine();
        if ( accentButton( ICON_FLOPPY "  Save PNG##kymo_png" ) ) {
            const std::string saved = saveWindowPng( ctx, "kymograph", "cuts", "heatmap", (double)sys.p.t );
            last_export_age_ = 0.f;
            last_export_     = saved.empty() ? "ERROR: could not write kymograph PNG"
                                             : ( "Saved: " + saved );
        }
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Save the current kymograph view to a PNG (captures the whole window)" );
        exportStatusLine( last_export_, last_export_age_ );
    };

    auto body_actions = [&]() {
        if ( dangerButton( ICON_XMARK "  Clear All##kymo_clr" ) )
            cuts.clear();
    };

    // --- toolbar: one flow of bubble/card items (matches the History viewer) ---
    // A collapsed group is a bubble; an expanded group is its card in the same
    // slot, so opening one only shifts the others. The card's X collapses it.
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
    item( "History", &card_history_, ICON_CROP, "History##bb_hist", body_history );
    item( "FFT", &card_fft_, ICON_CHART_LINE, "FFT##bb_fft", body_fft );
    item( "Export", &card_export_, ICON_DOWNLOAD, "Export##bb_export", body_export );
    item( "Actions", &card_actions_, ICON_XMARK, "Actions##bb_actions", body_actions );
    toolbarBubbleBarEnd();

    ImGui::Separator();

    if ( cuts.empty() ) {
        ImGui::TextDisabled( "No cuts tracked yet. In Line Cut mode, click 'Track' or right-click the plot." );
        endWindow();
        return;
    }

    // Cut list in a scrollable, resizable pane. Auto-fits its entries (capped so
    // the heatmaps below keep room) until the user drags the divider.
    const float avail_y = ImGui::GetContentRegionAvail().y;
    // A cut card is header + source/scale row + FFT/toggle row, each roughly a
    // frame high; estimating with two text rows clipped the toggle row.
    const float card_h  = 3.f * ImGui::GetFrameHeightWithSpacing();
    const float pad_y   = 2.f * ImGui::GetStyle().WindowPadding.y;
    const float needed  = pad_y + card_h * (float)std::max<std::size_t>( 1, cuts.size() );
    const float max_h   = std::max( card_h + pad_y, std::min( avail_y * 0.50f, avail_y - 100.f ) );
    const float auto_h  = std::clamp( needed, card_h + pad_y, max_h );
    const float list_h  = ( cut_list_h_ > 0.f ) ? std::clamp( cut_list_h_, card_h + pad_y, max_h ) : auto_h;
    cut_list_h_effective_ = list_h;

    ImGui::BeginChild( "##kymo_list", ImVec2( 0.f, list_h ), ImGuiChildFlags_Border );

    int to_delete = -1;
    for ( int i = 0; i < (int)cuts.size(); ++i ) {
        auto& tc = cuts[i];
        ImGui::PushID( i );
        (void)toggleChip( "##kymo_en", tc.enabled, Theme::accent() );
        ImGui::SameLine();
        ImGui::TextUnformatted( tc.label.c_str() );
        ImGui::SameLine();
        if ( dangerButton( ICON_XMARK "##kymo_del" ) ) to_delete = i;

        ImGui::Indent( 22.f );
        // Row A: source component + shared colormap / fixed-range row. No Log
        // here — the main heatmap has no log toggle.
        const SegmentItem comp_items[] = { { "|z|",   Theme::accent() },
                                           { "|z|^2", Theme::accent() },
                                           { "Re",    Theme::accent() },
                                           { "Im",    Theme::accent() },
                                           { "arg",   Theme::accent() } };
        int comp_int = (int)tc.display_comp;
        if ( segmentedSingle( "##comp", comp_items, 5, comp_int ) )
            tc.display_comp = (TrackedCut::DisplayComp)comp_int;
        ImGui::SameLine();
        {
            // The cut keeps its own serialized fields; the widget is a local
            // ScaleControls view over them (same pattern as the Matrix View).
            ScaleControls sc;
            sc.fix_range = tc.use_manual_range;
            sc.vmin      = (float)tc.manual_min;
            sc.vmax      = (float)tc.manual_max;
            sc.colormap  = tc.colormap_idx;
            if ( scaleControlsRow( "##kymo_scale", ctx.colormaps, sc,
                                   ScaleShowFixRange | ScaleShowColormap ) ) {
                tc.use_manual_range = sc.fix_range;
                tc.manual_min       = (double)sc.vmin;
                tc.manual_max       = (double)sc.vmax;
                tc.colormap_idx     = sc.colormap;
            }
        }
        // Row B: FFT windows + per-heatmap toggles, on their own line aligned
        // with row A's indent.
        ImGui::SetCursorPosY( ImGui::GetCursorPosY() + ImGui::GetTextLineHeightWithSpacing() );
        ImGui::SetCursorPosX( 22.f );
        (void)toggleChip( "k-FFT##sfft", tc.show_spatial_fft, Theme::accent() );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Open the k-space kymograph: spatial Fourier transform of each\n"
                               "recorded frame, showing the cut's momentum/energy content vs time." );
        ImGui::SameLine();
        (void)toggleChip( "f-FFT##tfft", tc.show_temporal_fft, Theme::accent() );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Open the spectrogram: temporal Fourier transform of each column,\n"
                               "showing the oscillation spectrum at every position along the cut." );
        ImGui::SameLine();
        (void)autoscaleButtons( "##kymo_auto_N", tc.main_follow );
        ImGui::SameLine();
        (void)toggleChip( "Mini##kymo_mini", tc.main_minimap, Theme::accent() );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Corner minimap on this cut's main heatmap" );
        ImGui::SameLine();
        (void)toggleChip( "Track##kymo_track", tc.main_track, Theme::accent() );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Draw the position of the maximum displayed value per frame\n"
                               "as a line over the main heatmap" );
        ImGui::SameLine();
        (void)toggleChip( "Now##kymo_now", tc.main_now, Theme::accent() );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Draw a cursor line at the current simulation time" );
        ImGui::Unindent( 22.f );
        ImGui::PopID();
    }
    if ( to_delete >= 0 )
        cuts.erase( cuts.begin() + to_delete );

    ImGui::EndChild();

    // Draggable divider between the cut list and the heatmaps.
    {
        const float split_max = std::max( 80.f, ImGui::GetContentRegionAvail().y - 80.f );
        float       top       = ( cut_list_h_ > 0.f ) ? cut_list_h_ : cut_list_h_effective_;
        if ( draggableSplitterV( "##kymo_split", top, 40.f, split_max ) ) cut_list_h_ = top;
    }

    int n_active = 0;
    for ( const auto& tc : cuts )
        if ( tc.enabled && !tc.times.empty() ) ++n_active;
    if ( n_active == 0 ) { endWindow(); return; }

    const float avail_h = ImGui::GetContentRegionAvail().y;
    const float plot_h  = std::max( 100.f, avail_h / (float)n_active - 6.f );
    const float bar_w   = 55.f;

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
                PHOENIX::Analysis::ArgmaxTrack at;
                PHOENIX::Analysis::argmaxTrack( flat, v.n_frames, v.n_cols, tc.times,
                                                v.frame_offset, phys_len, at );
                track_x = std::move( at.x );
                track_y = std::move( at.y );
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
                           tc.main_follow, tc.main_minimap, overlays );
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
    AxisFollow&            follow = spatial ? tc.sfft_follow : tc.tfft_follow;
    bool&                  minimap = spatial ? tc.sfft_minimap : tc.tfft_minimap;
    TrackedCut::FftComponent& comp = spatial ? tc.sfft_comp : tc.tfft_comp;
    bool&                  log     = spatial ? tc.sfft_log    : tc.tfft_log;
    FftCadence&            cadence = spatial ? tc.sfft_cadence : tc.tfft_cadence;

    // What this window does, in one line.
    ImGui::TextDisabled( "%s", spatial
        ? "k-FFT (k-space): spatial Fourier transform of each recorded frame \xe2\x86\x92 "
          "the cut's momentum/energy content evolving over time."
        : "f-FFT (spectrogram): temporal Fourier transform of each column \xe2\x86\x92 "
          "the oscillation spectrum at every position along the cut." );
    ImGui::Separator();

    // Controls: per-axis autoscale | Minimap | component | Log | FFT cadence.
    {
        (void)autoscaleButtons( "##fft_auto", follow );
        ImGui::SameLine();
        (void)toggleChip( "Minimap##fft_mini", minimap, Theme::accent() );
        ImGui::SameLine();
        const SegmentItem fft_comp_items[] = { { "|F|",        Theme::accent() },
                                               { "|F|\xc2\xb2", Theme::accent() },
                                               { "Re",         Theme::accent() },
                                               { "Im",         Theme::accent() } };
        int comp_int = (int)comp;
        if ( segmentedSingle( "##fft_comp", fft_comp_items, 4, comp_int ) )
            comp = (TrackedCut::FftComponent)comp_int;
        attachTooltip( "Spectrum component to display:\n"
                       "  |F|   magnitude spectrum\n"
                       "  |F|\xc2\xb2  power spectrum\n"
                       "  Re    real part of the complex FFT (signed)\n"
                       "  Im    imaginary part of the complex FFT (signed)" );
        ImGui::SameLine();
        ScaleControls sc;
        sc.log = log;
        (void)scaleControlsRow( "##fft_log", ctx.colormaps, sc, ScaleShowLog );
        log = sc.log;
        // The cadence row goes on its own line: combined with the controls
        // above it would overflow the popout's default width.
        ImGui::NewLine();
        (void)fftCadenceRow( spatial ? "##sfft_rate" : "##tfft_rate", cadence );
        attachTooltip( "How often this transform is recomputed. The transform is always\n"
                       "recomputed immediately when the displayed window changes." );
        ImGui::SameLine();
        if ( accentButton( ICON_FLOPPY "  Save PNG##kymofft_png" ) ) {
            const std::string saved = saveWindowPng( ctx, spatial ? "kymo_kfft" : "kymo_tfft",
                                                     tc.label, "heatmap", (double)ctx.system().p.t );
            last_export_age_ = 0.f;
            last_export_     = saved.empty() ? "ERROR: could not write FFT PNG" : ( "Saved: " + saved );
        }
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Save this FFT view to a PNG (captures the whole window)" );
        exportStatusLine( last_export_, last_export_age_ );
    }
    ImGui::Separator();

    if ( v.n_frames < 1 ) { endWindow(); return; }

    char plot_id[64];

    if ( spatial ) {
        // k-space kymograph: spatial FFT per frame.
        if ( v.n_cols < 4 ) {
            ImGui::TextDisabled( "Cut too short for a spatial FFT." );
            endWindow();
            return;
        }
        // data_changed forces an immediate recompute regardless of cadence — a
        // slow rate must not leave the FFT showing a window the user scrolled
        // away from. fftCadenceDue updates tc.sfft_last_time itself.
        const bool data_changed = ( tc.sfft_cache_offset != v.frame_offset ||
                                    tc.sfft_cache_n     != v.n_frames );
        if ( fftCadenceDue( tc.sfft_cadence, tc.sfft_last_time,
                            tc.sfft_cmplx.empty() || data_changed ) ) {
            PHOENIX::Analysis::KymoSpatialFft k;
            PHOENIX::Analysis::computeKymoSpatialFft( cutFlat( v ), v.n_frames, v.n_cols,
                                                      phys_len, k );
            tc.sfft_half_s       = k.half_s;
            tc.sfft_cmplx        = std::move( k.cmplx );
            tc.sfft_k_max        = k.k_max;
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
                       cmap, plot_h, bar_w, follow, minimap );
    } else {
        // Temporal spectrogram: per-column FFT across time.
        if ( v.n_frames < 4 ) {
            ImGui::TextDisabled( "Not enough frames for a temporal FFT." );
            endWindow();
            return;
        }
        // Same cadence rule as the k-FFT: data_changed always wins over the
        // rate; fftCadenceDue updates tc.tfft_last_time itself.
        const bool data_changed = ( tc.tfft_cache_offset != v.frame_offset ||
                                    tc.tfft_cache_n     != v.n_frames );
        if ( fftCadenceDue( tc.tfft_cadence, tc.tfft_last_time,
                            tc.tfft_cmplx.empty() || data_changed ) ) {
            PHOENIX::Analysis::KymoTemporalFft k;
            PHOENIX::Analysis::computeKymoTemporalFft( cutFlat( v ), v.n_frames, v.n_cols,
                                                       tc.times, v.frame_offset, k );
            tc.tfft_half_t       = k.half_t;
            tc.tfft_n_cols       = k.n_cols;
            tc.tfft_cmplx        = std::move( k.cmplx );
            tc.tfft_f_max        = k.f_max;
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
                       cmap, plot_h, bar_w, follow, minimap );
    }

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
