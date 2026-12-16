/**
 * @file tracked_cuts_window.cpp
 * @brief Kymograph window: tracked cuts, their heatmaps and the k-/f-FFT popouts.
 */

#ifdef SFML_RENDER

#include "gui/windows/tracked_cuts_window.hpp"

#include <algorithm>
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>
#include "imgui.h"
#include "imgui_internal.h"
#include "implot.h"
#include <limits>
#include "solver/solver.hpp"
#include "analysis/grid_coords.hpp"
#include "analysis/kymograph.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/image_overlays.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/render/panel_export.hpp"
#include "gui/render/value_transform.hpp"
#include "gui/windows/tracked_cuts.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Heatmap bounds along the cut axis for @p n_cols node-centred samples.
 * Sample i sits at the grid node `-L/2 + i * L / (n - 1)` (Analysis::GridAxis), so its pixel is centred on the node and the
 * bounds extend half a node step beyond the first and last node.
 * @param[in] phys_len [double] Physical length L of the cut axis [mum].
 * @param[in] n_cols [int] Number of samples along the cut.
 * @return [std::pair<double, double>] Lower and upper bound of the heatmap along the cut axis.
 */
std::pair<double, double> cutAxisBounds( double phys_len, int n_cols ) {
    const auto axis = PHOENIX::Analysis::GridAxis::of( phys_len, n_cols );
    return { axis.at( -0.5 ), axis.at( (double)n_cols - 0.5 ) };
}

/**
 * @brief The recorded component deque a display selection reads.
 * @param[in] tc [const TrackedCut&] Cut whose display component is selected.
 * @param[in,out] do_abs2 [bool&] Set to whether |z|² is applied on top of that component.
 * @return [const std::deque<std::vector<float>>*] Recorded frame deque of the selected component; never null.
 */
const std::deque<std::vector<float>>* srcFor( const TrackedCut& tc, bool& do_abs2 ) {
    do_abs2 = ( tc.display_comp == TrackedCut::DisplayComp::Abs2 );
    switch ( tc.display_comp ) {
        case TrackedCut::DisplayComp::Re:  return &tc.frames_re;
        case TrackedCut::DisplayComp::Im:  return &tc.frames_im;
        case TrackedCut::DisplayComp::Arg: return &tc.frames_arg;
        default: return &tc.frames_abs;
    }
}

/**
 * @brief The slice of the recorded history a heatmap window covers.
 */
struct CutView {
    int    n_frames = 0, frame_offset = 0, n_cols = 0; ///< Number of visible frames, index of the first visible frame, and number of positions per frame.
    const std::deque<std::vector<float>>* src = nullptr; ///< Recorded frames the view reads; owned by the TrackedCut.
    bool   do_abs2 = false; ///< Whether sampleAt() squares each value.
};

/**
 * @brief Resolves the visible frame range and component source for one cut.
 * @param[in] tc [const TrackedCut&] Cut to view.
 * @param[in] hist_window [int] Maximum number of newest frames to show.
 * @return [CutView] View covering the newest `min( hist_window, recorded )` frames.
 */
CutView cutView( const TrackedCut& tc, int hist_window ) {
    CutView v;
    v.n_cols       = tc.slice_len;
    v.n_frames     = std::min( hist_window, (int)tc.times.size() );
    v.frame_offset = (int)tc.times.size() - v.n_frames;
    v.src          = srcFor( tc, v.do_abs2 );
    return v;
}

/**
 * @brief Value of cut @p v at frame @p r and spatial index @p c.
 * @param[in] v [const CutView&] View to read.
 * @param[in] r [int] Frame index within the view.
 * @param[in] c [int] Position index along the cut; out-of-range positions read as 0.
 * @return [float] Value, squared when the view applies |z|^2.
 */
float sampleAt( const CutView& v, int r, int c ) {
    const auto& row = ( *v.src )[v.frame_offset + r];
    const float val = ( c < (int)row.size() ) ? row[c] : 0.f;
    return v.do_abs2 ? val * val : val;
}

/**
 * @brief Frame-major copy of the visible cut (rows = frames, cols = positions).
 * @param[in] v [const CutView&] View to flatten.
 * @return [std::vector<float>] Row-major buffer of `n_frames * n_cols` values.
 */
std::vector<float> cutFlat( const CutView& v ) {
    std::vector<float> flat( (size_t)v.n_frames * (size_t)v.n_cols, 0.f );
    for ( int r = 0; r < v.n_frames; ++r )
        for ( int c = 0; c < v.n_cols; ++c )
            flat[(size_t)r * (size_t)v.n_cols + c] = sampleAt( v, r, c );
    return flat;
}

/**
 * @brief Physical extent along the cut's spatial axis.
 * @param[in] ctx [const GuiContext&] GUI context supplying the system extents.
 * @param[in] tc [const TrackedCut&] Cut whose slice axis selects the extent.
 * @return [double] `L_y` for an axis-0 cut, `L_x` otherwise.
 */
double cutLength( const GuiContext& ctx, const TrackedCut& tc ) {
    return (double)( tc.slice_axis == 0 ? ctx.system().p.L_y : ctx.system().p.L_x );
}

/**
 * @brief Displayed value of one complex FFT bin under the selected filter.
 * The log scale is sign-preserving so Re and Im, which can go negative, stay
 * readable.
 * @param[in] comp [TrackedCut::FftComponent] Which part of the bin to display.
 * @param[in] log_scale [bool] true to apply the sign-preserving log10( 1 + |v| ).
 * @param[in] z [const std::complex<float>&] Spectrum bin.
 * @return [float] Displayed value for the bin.
 */
float fftFilterValue( TrackedCut::FftComponent comp, bool log_scale, const std::complex<float>& z ) {
    float v = 0.f;
    switch ( comp ) {
        case TrackedCut::FftComponent::Abs2: v = std::norm( z ); break;
        case TrackedCut::FftComponent::Re:   v = z.real();       break;
        case TrackedCut::FftComponent::Im:   v = z.imag();       break;
        default:                             v = std::abs( z );  break;
    }
    if ( log_scale )
        v = (float)signedLogValue( v );
    return v;
}

/**
 * @brief Fills a display buffer from a cached complex spectrum under a filter.
 * @param[in] cmplx [const std::vector<std::complex<float>>&] Row-major complex spectrum of `rows * cols` bins.
 * @param[in] rows [int] Number of rows.
 * @param[in] cols [int] Number of columns.
 * @param[in] comp [TrackedCut::FftComponent] Which part of each bin to display.
 * @param[in] log_scale [bool] true to apply the sign-preserving log scale.
 * @param[in,out] out [std::vector<float>&] Receives `rows * cols` display values.
 */
void buildFftDisplay( const std::vector<std::complex<float>>& cmplx,
                      int rows, int cols, TrackedCut::FftComponent comp, bool log_scale,
                      std::vector<float>& out ) {
    out.resize( (size_t)rows * (size_t)cols );
    for ( size_t i = 0; i < out.size(); i++ )
        out[i] = fftFilterValue( comp, log_scale, cmplx[i] );
}

/**
 * @brief Hook drawn inside a plot after its heatmap, for markers and guides.
 */
using HeatmapOverlays = std::function<void()>;

/**
 * @brief Draws a colormap scale bar plus the heatmap and its optional minimap.
 * Shared by the main kymograph and both FFT popouts. Following works through
 * AutoFit, and a per-axis zoom or pan clears that axis' flag inside
 * breakFollowOnInteraction(), so the user can hold e.g. a frequency band while
 * time keeps scrolling. The caller supplies the ImGui ID scope.
 * @param[in] id [const char*] ImPlot id of the plot.
 * @param[in] xlab [const char*] X axis label.
 * @param[in] ylab [const char*] Y axis label.
 * @param[in] data [const float*] Row-major values, `rows * cols` floats; already sanitised by sanitizeHeatmap().
 * @param[in] rows [int] Number of rows.
 * @param[in] cols [int] Number of columns.
 * @param[in] vmin [double] Value mapped to the bottom of the colormap; finite.
 * @param[in] vmax [double] Value mapped to the top of the colormap; finite and above @p vmin.
 * @param[in] x0 [double] Plot-space x of the left edge of the data.
 * @param[in] x1 [double] Plot-space x of the right edge of the data.
 * @param[in] y0 [double] Plot-space y of the bottom edge of the data.
 * @param[in] y1 [double] Plot-space y of the top edge of the data.
 * @param[in] cmap [ImPlotColormap] Colormap for the heatmap, scale bar and minimap.
 * @param[in] plot_h [float] Plot height in pixels.
 * @param[in] bar_w [float] Colormap scale bar width in pixels.
 * @param[in,out] follow [AxisFollow&] Per-axis follow state; held axes are pinned to the data window.
 * @param[in] show_minimap [bool] true to draw the minimap over the plot.
 * @param[in] overlays [const HeatmapOverlays&] Optional hook drawn inside the plot after the heatmap.
 */
void renderHeatmap( const char* id, const char* xlab, const char* ylab,
                    const float* data, int rows, int cols,
                    double vmin, double vmax,
                    double x0, double x1, double y0, double y1,
                    ImPlotColormap cmap, float plot_h, float bar_w,
                    AxisFollow& follow, bool show_minimap,
                    const HeatmapOverlays& overlays = {} ) {
    ImPlot::PushColormap( cmap );
    ImPlot::ColormapScale( "##ks", vmin, vmax, ImVec2( bar_w, plot_h ), std::fabs( vmax - vmin ) >= 0.1 ? "%.3g" : "%.1g" );
    ImGui::SameLine();

    double vp[4] = { x0, x1, y0, y1 };
    ImVec2 plot_pos, plot_size;
    if ( ImPlot::BeginPlot( id, ImVec2( -1.f, plot_h ) ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( follow, xf, yf );
        ImPlot::SetupAxes( xlab, ylab, xf, yf );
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

/**
 * @brief Width of the colormap scale bar next to a heatmap.
 * @return [float] Width in pixels at the current font size.
 */
float colorbarWidth() { return Layout::px( 72.f ); }

/**
 * @brief Height that lets a plot fill the rest of the current window or card.
 * @return [float] Remaining content height in pixels, never below a usable minimum.
 */
float fillHeight() { return std::max( Layout::px( 80.f ), ImGui::GetContentRegionAvail().y - ImGui::GetStyle().ItemSpacing.y - 2.f ); }

/**
 * @brief Whether the per-frame maximum track means something for the displayed component.
 * The argmax of Re, Im or arg jumps between lobes of an oscillating field, so the track is
 * offered only for the magnitude components.
 * @param[in] tc [const TrackedCut&] Cut whose display component is checked.
 * @return [bool] True for |z| and |z|^2.
 */
bool trackMeaningful( const TrackedCut& tc ) {
    return tc.display_comp == TrackedCut::DisplayComp::Abs || tc.display_comp == TrackedCut::DisplayComp::Abs2;
}


/**
 * @brief Recomputes a cut's spatial FFT when due and draws the k-space heatmap, filling the window.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the system extent and colormaps.
 * @param[in,out] tc [TrackedCut&] Cut whose spatial FFT cache is refreshed.
 * @param[in] cut_idx [int] Index of the cut, used for the plot id.
 * @param[in] v [const CutView&] Visible frame range of the cut.
 */
void drawSpatialHeatmap( GuiContext& ctx, TrackedCut& tc, int cut_idx, const CutView& v ) {
    if ( v.n_cols < 4 ) {
        ImGui::TextDisabled( "Cut too short for a spatial FFT." );
        return;
    }
    const double phys_len = cutLength( ctx, tc );
    const bool data_changed = ( tc.sfft_cache_offset != v.frame_offset || tc.sfft_cache_n != v.n_frames );
    if ( fftCadenceDue( tc.sfft_cadence, tc.sfft_last_time, tc.sfft_cmplx.empty() || data_changed ) ) {
        PHOENIX::Analysis::KymoSpatialFft k;
        PHOENIX::Analysis::computeKymoSpatialFft( cutFlat( v ), v.n_frames, v.n_cols, phys_len, k );
        tc.sfft_half_s       = k.half_s;
        tc.sfft_cmplx        = std::move( k.cmplx );
        tc.sfft_k_max        = k.k_max;
        tc.sfft_cache_offset = v.frame_offset;
        tc.sfft_cache_n      = v.n_frames;
        ++tc.sfft_serial;
    }

    auto& hc = tc.sfft_cache;
    const std::string key = std::to_string( tc.sfft_serial ) + "|" + std::to_string( (int)tc.sfft_comp ) + "|" +
                            std::to_string( tc.sfft_log ) + "|" + std::to_string( v.n_frames );
    if ( key != hc.key ) {
        hc.key = key;
        buildFftDisplay( tc.sfft_cmplx, v.n_frames, tc.sfft_half_s, tc.sfft_comp, tc.sfft_log, hc.data );
        hc.vmin = hc.vmax = std::numeric_limits<double>::quiet_NaN();
        sanitizeHeatmap( hc.data, hc.vmin, hc.vmax );
    }

    const int cmap_id = ctx.colormaps.implotColormap( tc.colormap_idx );
    const ImPlotColormap cmap = ( cmap_id >= 0 ) ? static_cast<ImPlotColormap>( cmap_id ) : ImPlotColormap_Viridis;
    const double t_lo = (double)tc.times[v.frame_offset];
    const double t_hi = (double)tc.times[v.frame_offset + v.n_frames - 1];
    char plot_id[64];
    std::snprintf( plot_id, sizeof( plot_id ), "##sfft_%d", cut_idx );
    renderHeatmap( plot_id, axisLabel( "k", Unit::Kind::WaveNumber ).c_str(), axisLabel( "Time", Unit::Kind::Time ).c_str(),
                   hc.data.data(), v.n_frames, tc.sfft_half_s, hc.vmin, hc.vmax, 0.0, tc.sfft_k_max, t_lo, t_hi,
                   cmap, fillHeight(), colorbarWidth(), tc.sfft_follow, tc.sfft_minimap );
}

/**
 * @brief Recomputes a cut's temporal FFT when due and draws the spectrogram, filling the window.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the system extent and colormaps.
 * @param[in,out] tc [TrackedCut&] Cut whose temporal FFT cache is refreshed.
 * @param[in] cut_idx [int] Index of the cut, used for the plot id.
 * @param[in] v [const CutView&] Visible frame range of the cut.
 */
void drawTemporalHeatmap( GuiContext& ctx, TrackedCut& tc, int cut_idx, const CutView& v ) {
    if ( v.n_frames < 4 ) {
        ImGui::TextDisabled( "Not enough frames for a temporal FFT." );
        return;
    }
    const double phys_len = cutLength( ctx, tc );
    const bool data_changed = ( tc.tfft_cache_offset != v.frame_offset || tc.tfft_cache_n != v.n_frames );
    if ( fftCadenceDue( tc.tfft_cadence, tc.tfft_last_time, tc.tfft_cmplx.empty() || data_changed ) ) {
        PHOENIX::Analysis::KymoTemporalFft k;
        PHOENIX::Analysis::computeKymoTemporalFft( cutFlat( v ), v.n_frames, v.n_cols, tc.times, v.frame_offset, k );
        tc.tfft_half_t       = k.half_t;
        tc.tfft_n_cols       = k.n_cols;
        tc.tfft_cmplx        = std::move( k.cmplx );
        tc.tfft_f_max        = k.f_max;
        tc.tfft_cache_offset = v.frame_offset;
        tc.tfft_cache_n      = v.n_frames;
        ++tc.tfft_serial;
    }

    auto& hc = tc.tfft_cache;
    const std::string key = std::to_string( tc.tfft_serial ) + "|" + std::to_string( (int)tc.tfft_comp ) + "|" +
                            std::to_string( tc.tfft_log );
    if ( key != hc.key ) {
        hc.key = key;
        buildFftDisplay( tc.tfft_cmplx, tc.tfft_half_t, tc.tfft_n_cols, tc.tfft_comp, tc.tfft_log, hc.data );
        hc.vmin = hc.vmax = std::numeric_limits<double>::quiet_NaN();
        sanitizeHeatmap( hc.data, hc.vmin, hc.vmax );
    }

    const int cmap_id = ctx.colormaps.implotColormap( tc.colormap_idx );
    const ImPlotColormap cmap = ( cmap_id >= 0 ) ? static_cast<ImPlotColormap>( cmap_id ) : ImPlotColormap_Viridis;
    const std::string xlab = axisLabel( tc.slice_axis == 0 ? "y" : "x", Unit::Kind::Length );
    char plot_id[64];
    std::snprintf( plot_id, sizeof( plot_id ), "##tfft_%d", cut_idx );
    const auto x_bounds = cutAxisBounds( phys_len, tc.tfft_n_cols );
    renderHeatmap( plot_id, xlab.c_str(), axisLabel( "Frequency", Unit::Kind::Frequency ).c_str(),
                   hc.data.data(), tc.tfft_half_t, tc.tfft_n_cols, hc.vmin, hc.vmax,
                   x_bounds.first, x_bounds.second, 0.0, tc.tfft_f_max,
                   cmap, fillHeight(), colorbarWidth(), tc.tfft_follow, tc.tfft_minimap );
}

}

void TrackedCutsWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    auto& cuts = ctx.tracked_cuts.cuts;
    for ( auto& tc : cuts )
        if ( !tc.cadence_seeded ) {
            tc.sfft_cadence.interval_s = tc.tfft_cadence.interval_s = fft_interval_s_;
            tc.cadence_seeded = true;
        }

    beginWindow( ctx, "Kymograph##kymo", &open, 0, WindowSize::Large );

    renderToolbar( ctx );

    if ( cuts.empty() ) {
        (void)emptyState( ICON_CROP, "No cuts tracked yet. In a matrix view switch to Line Cut mode and press Track, "
                                     "or right-click the plot, to record a cut here." );
        endWindow();
        return;
    }

    renderCards( ctx );

    endWindow();
}

void TrackedCutsWindow::renderToolbar( GuiContext& ctx ) {
    auto& cuts = ctx.tracked_cuts.cuts;
    windowToolbarBegin();
    toolbarPopover( "history", ICON_CROP, "History", [&] { renderHistoryMenu( ctx ); }, ToolbarSide::Left,
                    "How many frames are shown and kept, and the defaults of new cuts" );
    toolbarPopover( "fft", ICON_CHART_LINE, "FFT rate", [&] { renderFftRateMenu( ctx ); }, ToolbarSide::Left,
                    "How often the k-FFT and f-FFT windows recompute" );
    toolbarPopover( "actions", ICON_XMARK, "Clear", [&] {
        if ( dangerButton( ICON_XMARK "  Remove all cuts##kymo_clr" ) ) cuts.clear();
    }, ToolbarSide::Left, "Remove every tracked cut" );
    toolbarPopover( "export", ICON_DOWNLOAD, "Export", [&] { renderExportMenu( ctx ); }, ToolbarSide::Right );
    windowToolbarEnd();
}

void TrackedCutsWindow::renderHistoryMenu( GuiContext& ctx ) {
    auto& cuts     = ctx.tracked_cuts.cuts;
    int&  max_hist = ctx.tracked_cuts.max_hist;

    HistoryWindowControl h{ hist_window_, max_hist };
    if ( historyWindowRow( "##kymo_win", h ) ) {
        hist_window_ = h.window;
        ctx.tracked_cuts.setMaxHist( ctx, h.max );
    }
    size_t bytes = 0, frames_used = 0;
    for ( const auto& tc : cuts ) {
        const size_t frames = tc.times.size();
        bytes += frames * sizeof( float );
        bytes += frames * (size_t)std::max( 0, tc.slice_len ) * 4 * sizeof( float );
        if ( frames_used == 0 && frames > 0 ) frames_used = frames;
    }
    ImGui::TextDisabled( "%s", bufferMemoryText( frames_used, bytes, max_hist ).c_str() );

    sectionHeader( "Next tracked cut" );
    auto& ns = ctx.tracked_cuts.new_spec;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Component" );
    ImGui::SameLine();
    (void)trackComponentCombo( "##kymo_new_comp", ns.comp );
    attachTooltip( "`comp`: the component the next tracked cut is exported and analysed in." );
    (void)labeledSwitch( "Record max position", ns.track_argmax, "##kymo_new_track" );
    attachTooltip( "`track`: record the position of the per-frame maximum of the next tracked cut." );
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "CSV suffix" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( Layout::fieldMd() );
    (void)ImGui::InputTextWithHint( "##kymo_new_out", "out", &ns.out_suffix );
    attachTooltip( "`out`: file-name suffix of the next tracked cut's CSVs." );
}

void TrackedCutsWindow::renderFftRateMenu( GuiContext& ctx ) {
    (void)inlineFloat( "Default FFT rate", "##kymo_fftiv", &fft_interval_s_, Layout::fieldXl(), "%.1fs" );
    fft_interval_s_ = std::clamp( fft_interval_s_, 0.1f, 10.f );
    attachTooltip( "Default interval between FFT recomputes, seeded into every\n"
                   "newly tracked cut. Each FFT window has its own rate control;\n"
                   "the transform is always recomputed immediately when the\n"
                   "displayed window changes." );
    if ( ghostButton( "Apply to all cuts##kymo_fft_all" ) )
        for ( auto& tc : ctx.tracked_cuts.cuts ) {
            tc.sfft_cadence.interval_s = fft_interval_s_;
            tc.tfft_cadence.interval_s = fft_interval_s_;
        }
    attachTooltip( "Write this rate into the k-FFT and f-FFT of every existing cut" );
}

void TrackedCutsWindow::renderExportMenu( GuiContext& ctx ) {
    auto& sys = ctx.system();
    if ( ghostButton( ICON_DOWNLOAD "  Export CSV##kymo_exp" ) ) {
        const std::string dir = exportDir( sys, ExportKind::Csv );
        int written = 0;
        if ( auto* eng = ctx.analysisEngine() ) {
            auto lock = ctx.solver_ctl.displayLock();
            for ( const auto& tc : ctx.tracked_cuts.cuts ) {
                if ( !tc.enabled || tc.times.empty() || tc.slice_len <= 0 ) continue;
                eng->setCutComponent( tc.engine_idx, (PHOENIX::Analysis::CutComp)(int)tc.display_comp );
                eng->setCutTrack( tc.engine_idx, tc.main_track );
                written += (int)eng->writeCutFiles( tc.engine_idx, dir );
            }
        }
        if ( written > 0 )
            last_export_.set( "Saved " + std::to_string( written ) + " cut CSV(s) to " + dir );
        else
            last_export_.set( "No tracked cut to export" );
    }
    attachTooltip( "Export each tracked cut through the analysis engine: kymograph (selected component), k-FFT and f-FFT CSVs, as a CLI run writes them" );
    ImGui::SameLine();
    if ( accentButton( ICON_FLOPPY "  Save PNG##kymo_png" ) ) {
        const std::string saved = saveWindowPng( ctx, "kymograph", "cuts", "heatmap", (double)sys.p.t );
        last_export_.set( saved.empty() ? "ERROR: could not write kymograph PNG" : ( "Saved: " + saved ) );
    }
    attachTooltip( "Save the current kymograph view to a PNG (captures the whole window)" );
    last_export_.draw();
}

void TrackedCutsWindow::renderCards( GuiContext& ctx ) {
    auto& cuts = ctx.tracked_cuts.cuts;
    const ImGuiStyle& st = ImGui::GetStyle();

    const ImVec2 card_pad( Layout::px( 8.f ), Layout::px( 6.f ) );
    header_lines_.resize( cuts.size(), 1 );
    const auto  headerH  = [&]( std::size_t i ) {
        const float rows = (float)std::max( 1, header_lines_[i] );
        return rows * ImGui::GetFrameHeight() + ( rows - 1.f ) * st.ItemSpacing.y + 2.f * card_pad.y;
    };
    int n_active = 0;
    for ( const auto& tc : cuts )
        if ( tc.enabled && !tc.times.empty() ) ++n_active;
    const int   n_collapsed = (int)cuts.size() - n_active;
    float collapsed_h = 0.f;
    for ( std::size_t i = 0; i < cuts.size(); ++i )
        if ( !( cuts[i].enabled && !cuts[i].times.empty() ) ) collapsed_h += headerH( i );
    const float spare       = ImGui::GetContentRegionAvail().y - (float)cuts.size() * st.ItemSpacing.y
                            - collapsed_h;
    const float card_h      = std::max( Layout::px( 230.f ), spare / (float)std::max( 1, n_active ) );

    int to_delete = -1;
    for ( int i = 0; i < (int)cuts.size(); ++i ) {
        auto& tc = cuts[i];
        const bool shown = tc.enabled && !tc.times.empty();
        ImGui::PushID( i );
        ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, card_pad );
        ImGui::BeginChild( "##kymo_card", ImVec2( 0.f, shown ? card_h : headerH( (std::size_t)i ) ), ImGuiChildFlags_Border,
                           ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse );
        ImGui::PopStyleVar();
        if ( renderCardHeader( ctx, tc, header_lines_[(std::size_t)i] ) ) to_delete = i;
        if ( shown ) renderMainHeatmap( ctx, tc, i );
        ImGui::EndChild();
        ImGui::PopID();
    }
    if ( to_delete >= 0 ) removeCut( ctx, to_delete );
}

bool TrackedCutsWindow::renderCardHeader( GuiContext& ctx, TrackedCut& tc, int& rows ) {
    rows = 1;
    const float spacing  = ImGui::GetStyle().ItemSpacing.x;
    const float pill_w   = Layout::px( 46.f );
    const auto  flowNext = [&]( float w ) {
        if ( !sameLineOrWrapWidth( w ) ) ++rows;
    };
    const auto switchUnitW = [&]( const char* label ) { return ImGui::CalcTextSize( label ).x + spacing + pill_w; };

    (void)switchControl( "##kymo_en", tc.enabled, nullptr, "Show this cut's kymograph" );
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( tc.label.c_str() );
    attachTooltip( tc.slice_axis == 0 ? "Cut along y at column %d" : "Cut along x at row %d", tc.slice_index );

    const SegmentItem comp_items[] = { { "|z|",    Theme::accent(), "Magnitude" },
                                       { "|z|\xc2\xb2", Theme::accent(), "Intensity" },
                                       { "Re",     Theme::accent(), "Real part" },
                                       { "Im",     Theme::accent(), "Imaginary part" },
                                       { "arg",    Theme::accent(), "Phase" } };
    int   comp_int = (int)tc.display_comp;
    float comp_w   = 0.f;
    for ( const auto& it : comp_items ) comp_w += ImGui::CalcTextSize( it.label ).x + 24.f;
    flowNext( comp_w );
    if ( segmentedSingle( "##comp", comp_items, 5, comp_int ) )
        tc.display_comp = (TrackedCut::DisplayComp)comp_int;

    flowNext( ImGui::CalcTextSize( ICON_SLIDERS "  Display" ).x + 2.f * ImGui::GetStyle().FramePadding.x );
    if ( ghostButton( ICON_SLIDERS "  Display##kymo_disp" ) ) ImGui::OpenPopup( "##kymo_display" );
    attachTooltip( "Colour range, colormap, autoscale and overlays of this heatmap" );
    if ( ImGui::BeginPopup( "##kymo_display" ) ) {
        renderDisplayMenu( ctx, tc );
        ImGui::EndPopup();
    }
    flowNext( switchUnitW( "k-FFT" ) );
    (void)labeledSwitch( "k-FFT", tc.show_spatial_fft, "##sfft",
                         "Open the k-space kymograph: spatial Fourier transform of each\n"
                         "recorded frame, showing the cut's momentum content vs time." );
    flowNext( switchUnitW( "f-FFT" ) );
    (void)labeledSwitch( "f-FFT", tc.show_temporal_fft, "##tfft",
                         "Open the spectrogram: temporal Fourier transform of each column,\n"
                         "showing the oscillation spectrum at every position along the cut." );

    const float btn_w = ImGui::GetFrameHeight();
    flowNext( btn_w );
    ImGui::SetCursorPosX( ImGui::GetWindowContentRegionMax().x - btn_w );
    const bool remove = dangerButton( ICON_XMARK "##kymo_del", ImVec2( btn_w, 0.f ) );
    attachTooltip( "Remove this cut" );
    return remove;
}

void TrackedCutsWindow::renderDisplayMenu( GuiContext& ctx, TrackedCut& tc ) {
    ScaleControls sc;
    sc.fix_range = tc.use_manual_range;
    sc.vmin      = (float)tc.manual_min;
    sc.vmax      = (float)tc.manual_max;
    sc.colormap  = tc.colormap_idx;
    if ( scaleControlsRow( "##kymo_scale", ctx.colormaps, sc, ScaleShowFixRange | ScaleShowColormap ) ) {
        tc.use_manual_range = sc.fix_range;
        tc.manual_min       = (double)sc.vmin;
        tc.manual_max       = (double)sc.vmax;
        tc.colormap_idx     = sc.colormap;
    }
    sectionHeader( "View" );
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Follow newest" );
    ImGui::SameLine();
    (void)autoscaleButtons( "##kymo_auto_N", tc.main_follow );
    (void)labeledSwitch( "Minimap", tc.main_minimap, "##kymo_mini", "Corner minimap on this cut's heatmap" );
    (void)labeledSwitch( "Current-time line", tc.main_now, "##kymo_now", "Draw a cursor line at the current simulation time" );
    {
        const bool meaningful = trackMeaningful( tc );
        ScopedDisabled lock( !meaningful );
        (void)labeledSwitch( "Max-position track", tc.main_track, "##kymo_track",
                             "Draw the position of the maximum displayed value per frame as a line over the heatmap" );
        if ( !meaningful ) attachTooltip( "The maximum track is only meaningful for |z| and |z|\xc2\xb2" );
    }
}

void TrackedCutsWindow::removeCut( GuiContext& ctx, int index ) {
    auto& cuts = ctx.tracked_cuts.cuts;
    const int removed_idx = cuts[(std::size_t)index].engine_idx;
    if ( auto* eng = ctx.analysisEngine() ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        if ( eng->removeCut( removed_idx ) )
            for ( auto& tc : cuts )
                if ( tc.engine_idx > removed_idx ) --tc.engine_idx;
    }
    cuts.erase( cuts.begin() + index );
}

void TrackedCutsWindow::renderMainHeatmap( GuiContext& ctx, TrackedCut& tc, int index ) {
    const CutView v = cutView( tc, hist_window_ );
    if ( v.n_frames < 1 ) return;

    const double phys_len = cutLength( ctx, tc );
    const auto   x_bounds = cutAxisBounds( phys_len, v.n_cols );
    const double x_min    = x_bounds.first;
    const double x_max    = x_bounds.second;
    const double t_lo     = (double)tc.times[v.frame_offset];
    const double t_hi     = (double)tc.times[v.frame_offset + v.n_frames - 1];
    const double cur_t    = (double)ctx.system().p.t;
    const bool   track_on = tc.main_track && trackMeaningful( tc );

    auto& hc = tc.main_cache;
    const std::string key = std::to_string( tc.engine_version ) + "|" + std::to_string( v.n_frames ) + "|" +
                            std::to_string( v.frame_offset ) + "|" + std::to_string( (int)tc.display_comp ) + "|" +
                            std::to_string( tc.use_manual_range ) + "|" + std::to_string( tc.manual_min ) + "|" +
                            std::to_string( tc.manual_max ) + "|" + std::to_string( track_on ) + "|" +
                            std::to_string( phys_len );
    if ( key != hc.key ) {
        hc.key  = key;
        hc.data = cutFlat( v );
        constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
        hc.vmin = tc.use_manual_range ? tc.manual_min : kNaN;
        hc.vmax = tc.use_manual_range ? tc.manual_max : kNaN;
        sanitizeHeatmap( hc.data, hc.vmin, hc.vmax );
        hc.track_x.clear();
        hc.track_y.clear();
        if ( track_on && v.n_frames >= 2 ) {
            PHOENIX::Analysis::ArgmaxTrack at;
            PHOENIX::Analysis::argmaxTrack( hc.data, v.n_frames, v.n_cols, tc.times, v.frame_offset, phys_len, at );
            hc.track_x = std::move( at.x );
            hc.track_y = std::move( at.y );
        }
    }

    HeatmapOverlays overlays;
    if ( track_on || tc.main_now ) {
        overlays = [&]() {
            if ( tc.main_now && cur_t >= t_lo && cur_t <= t_hi ) {
                const double now_d = cur_t;
                ImPlotSpec _s; _s.LineColor = Theme::withAlpha( Theme::danger(), 0.8f ); _s.LineWeight = 1.2f;
                _s.Flags = ImPlotInfLinesFlags_Horizontal;
                ImPlot::PlotInfLines( "##now_line", &now_d, 1, _s );
            }
            if ( track_on && hc.track_x.size() >= 2 ) {
                ImPlotSpec _s; _s.LineColor = Theme::overlay( Theme::Overlay::Probe, 0.95f ); _s.LineWeight = 2.f;
                ImPlot::PlotLine( "##max_track", hc.track_x.data(), hc.track_y.data(), (int)hc.track_x.size(), _s );
            }
        };
    }

    const int cmap_id = ctx.colormaps.implotColormap( tc.colormap_idx );
    const ImPlotColormap cmap = ( cmap_id >= 0 ) ? static_cast<ImPlotColormap>( cmap_id ) : ImPlotColormap_Viridis;
    const std::string xlab = axisLabel( tc.slice_axis == 0 ? "y" : "x", Unit::Kind::Length );

    char plot_id[64];
    std::snprintf( plot_id, sizeof( plot_id ), "##kymo_%d", index );
    renderHeatmap( plot_id, xlab.c_str(), axisLabel( "Time", Unit::Kind::Time ).c_str(), hc.data.data(), v.n_frames, v.n_cols,
                   hc.vmin, hc.vmax, x_min, x_max, t_lo, t_hi, cmap, fillHeight(), colorbarWidth(),
                   tc.main_follow, tc.main_minimap, overlays );
}

void TrackedCutsWindow::renderFftWindow( GuiContext& ctx, int cut_idx, bool spatial ) {
    if ( cut_idx < 0 || cut_idx >= (int)ctx.tracked_cuts.cuts.size() ) return;
    auto& tc = ctx.tracked_cuts.cuts[cut_idx];

    bool& open_flag = spatial ? tc.show_spatial_fft : tc.show_temporal_fft;
    if ( !open_flag || tc.times.empty() ) return;

    const std::string id = kymoFftWindowId( tc.label, cut_idx, spatial );
    if ( const ImGuiWindow* kymo = ImGui::FindWindowByName( "Kymograph##kymo" ); kymo && kymo->DockId != 0 )
        ImGui::SetNextWindowDockID( kymo->DockId, ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, id.c_str(), &open_flag, 0, WindowSize::Medium ) ) {
        endWindow();
        return;
    }

    renderFftToolbar( ctx, tc, spatial );
    ImGui::TextDisabled( "%s", spatial ? "Spatial FFT of each frame: the cut's momentum content over time."
                                       : "Temporal FFT of each column: the oscillation spectrum along the cut." );

    const CutView v = cutView( tc, hist_window_ );
    if ( v.n_frames < 1 ) {
        endWindow();
        return;
    }
    if ( spatial ) drawSpatialHeatmap( ctx, tc, cut_idx, v );
    else           drawTemporalHeatmap( ctx, tc, cut_idx, v );

    endWindow();
}

void TrackedCutsWindow::renderFftToolbar( GuiContext& ctx, TrackedCut& tc, bool spatial ) {
    AxisFollow&               follow  = spatial ? tc.sfft_follow : tc.tfft_follow;
    bool&                     minimap = spatial ? tc.sfft_minimap : tc.tfft_minimap;
    TrackedCut::FftComponent& comp    = spatial ? tc.sfft_comp : tc.tfft_comp;
    bool&                     log     = spatial ? tc.sfft_log : tc.tfft_log;
    FftCadence&               cadence = spatial ? tc.sfft_cadence : tc.tfft_cadence;

    windowToolbarBegin();
    toolbarPopover( "display", ICON_SLIDERS, "Display", [&] {
        const SegmentItem items[] = { { "|F|",          Theme::accent(), "Magnitude spectrum" },
                                      { "|F|\xc2\xb2", Theme::accent(), "Power spectrum" },
                                      { "Re",           Theme::accent(), "Real part of the complex FFT (signed)" },
                                      { "Im",           Theme::accent(), "Imaginary part of the complex FFT (signed)" } };
        int comp_int = (int)comp;
        if ( segmentedSingle( "##fft_comp", items, 4, comp_int ) ) comp = (TrackedCut::FftComponent)comp_int;
        ImGui::NewLine();
        (void)labeledSwitch( "Log scale", log, "##fft_log", "Sign-preserving log10( 1 + |v| ) of the displayed value" );
        (void)labeledSwitch( "Minimap", minimap, "##fft_mini", "Corner minimap on the heatmap" );
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Follow newest" );
        ImGui::SameLine();
        (void)autoscaleButtons( "##fft_auto", follow );
    } );
    toolbarPopover( "rate", ICON_ROTATE_LEFT, "Recompute", [&] {
        (void)fftCadenceRow( spatial ? "##sfft_rate" : "##tfft_rate", cadence );
        ImGui::TextDisabled( "The transform is always recomputed at once when the displayed window changes." );
    }, ToolbarSide::Left, "How often this transform is recomputed" );
    toolbarPopover( "save", ICON_FLOPPY, "Save PNG", [&] {
        if ( accentButton( ICON_FLOPPY "  Save window as PNG##kymofft_png" ) ) {
            const std::string saved = saveWindowPng( ctx, spatial ? "kymo_kfft" : "kymo_tfft",
                                                     tc.label, "heatmap", (double)ctx.system().p.t );
            last_export_.set( saved.empty() ? "ERROR: could not write FFT PNG" : ( "Saved: " + saved ) );
        }
        last_export_.draw();
    }, ToolbarSide::Right );
    windowToolbarEnd();
}

}

#endif
