/**
 * @file tracked_points_window.cpp
 * @brief "Time Evolution" window: per-point cards and their time-series plots.
 */

#ifdef SFML_RENDER

#include "gui/windows/tracked_points_window.hpp"

#include <algorithm>
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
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
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/image_overlays.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/tracked_points.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Analysis;

namespace {

constexpr unsigned kTsMaskAll = CompAbs | CompAbs2 | CompRe | CompIm | CompArg; ///< Components a time-series plot can show; CompZ is an FFT input only.

/**
 * @brief Shortens @p text to fit @p max_w, backing up to a UTF-8 character boundary and appending an ellipsis.
 * @param[in] text [const std::string&] Text to fit.
 * @param[in] max_w [float] Available width in pixels.
 * @return [std::string] @p text unchanged when it fits, otherwise its longest fitting prefix followed by an ellipsis.
 */
std::string ellipsize( const std::string& text, float max_w ) {
    std::string out = text;
    while ( !out.empty() && ImGui::CalcTextSize( out.c_str() ).x > max_w )
        out.pop_back();
    while ( !out.empty() ) {
        const unsigned char c = (unsigned char)out.back();
        if ( c < 0x80 || c >= 0xC0 ) break;
        out.pop_back();
    }
    if ( out != text ) out += "\xe2\x80\xa6";
    return out;
}

/**
 * @brief Colour swatch of a point; clicking opens the picker.
 * @param[in] id [const char*] ImGui id of the swatch.
 * @param[in,out] tp [TrackedPoint&] Point whose colour is edited.
 */
void pointColorEdit( const char* id, TrackedPoint& tp ) {
    float cw[4] = { tp.color.x, tp.color.y, tp.color.z, tp.color.w };
    if ( ImGui::ColorEdit4( id, cw,
            ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel | ImGuiColorEditFlags_NoTooltip ) )
        tp.color = ImVec4( cw[0], cw[1], cw[2], cw[3] );
}

/**
 * @brief Pans the first matrix panel that shows the point's matrix so the point's pixel is centred.
 * @param[in,out] ctx [GuiContext&] Context owning the panels.
 * @param[in] tp [const TrackedPoint&] Point to centre on.
 * @param[in] switch_to_image2d [bool] true also switches that panel to the 2D image view.
 */
void centrePanelOnPoint( GuiContext& ctx, const TrackedPoint& tp, bool switch_to_image2d ) {
    for ( auto& pan : ctx.panels.panels ) {
        if ( pan.selected != tp.matrix_idx || pan.image.width <= 0 || pan.image.height <= 0 ) continue;
        if ( switch_to_image2d ) pan.view_mode = MatrixPanel::ViewMode::Image2D;
        const float u     = ( tp.col + 0.5f ) / (float)pan.image.width;
        const float v     = rowToScreenV( tp.row, pan.image.height );
        const float uv_sz = std::min( 1.0f / pan.zoom_scale, 1.0f );
        pan.pan_u = std::clamp( u - uv_sz * 0.5f, 0.0f, 1.0f - uv_sz );
        pan.pan_v = std::clamp( v - uv_sz * 0.5f, 0.0f, 1.0f - uv_sz );
        return;
    }
}

/**
 * @brief Total footprint, in bytes, of every array a point stores.
 * @param[in] points [const std::vector<TrackedPoint>&] Tracked points whose stored series are summed.
 * @return [std::size_t] Size in bytes of the mirrored samples of all points.
 */
std::size_t trackedBytes( const std::vector<TrackedPoint>& points ) {
    std::size_t n = 0;
    constexpr std::size_t kF = sizeof( float );
    for ( const auto& tp : points ) {
        n += tp.times.size() * kF;
        n += tp.values_abs.size() * kF;
        n += tp.values_re.size() * kF;
        n += tp.values_im.size() * kF;
        n += tp.values_arg.size() * kF;
    }
    return n;
}

/**
 * @brief One-line frequency resolution, Nyquist limit and buffer-memory readout for the Buffer popover.
 * Δt is the mean sample spacing of the first enabled point, the resolution is 1/(N·Δt) and
 * the Nyquist limit is 1/(2·Δt). Fewer than two samples or a zero span is reported as no data.
 * @param[in] points [const std::vector<TrackedPoint>&] Tracked points; the first enabled point with at least two samples sets the sample spacing.
 * @param[in] hist_window [int] Maximum number of newest samples the frequency resolution is computed over.
 * @param[in] cap [int] Retained buffer capacity per point, passed to the memory text.
 * @return [std::string] The readout text, or "no data yet" when no point has a usable sample spacing.
 */
std::string bufferReadout( const std::vector<TrackedPoint>& points, int hist_window, int cap ) {
    float mean_dt = 0.f;
    int   n_avail = 0;
    for ( const auto& tp : points ) {
        if ( !tp.enabled || tp.times.size() < 2 ) continue;
        mean_dt = ( tp.times.back() - tp.times.front() ) / (float)( (int)tp.times.size() - 1 );
        n_avail = (int)tp.times.size();
        break;
    }
    if ( mean_dt <= 0.f || n_avail < 2 ) return "no data yet";
    const int      N     = std::min( hist_window, n_avail );
    const size_t bytes   = trackedBytes( points );
    return "Frequency step " + formatValue( 1.0 / ( (double)N * (double)mean_dt ), Unit::Kind::Frequency ) +
           "  \xc2\xb7  Nyquist " + formatValue( 0.5 / (double)mean_dt, Unit::Kind::Frequency ) +
           "  \xc2\xb7  " + bufferMemoryText( (size_t)n_avail, bytes, cap );
}

}

void TrackedPointsWindow::trimHistoryLocked( GuiContext& ctx, int cap ) {
    auto lock = ctx.solver_ctl.displayLock();
    const size_t c = (size_t)std::max( 10, cap );
    for ( auto& tp : ctx.tracked_points.points ) {
        trimFront( tp.times, c );
        trimFront( tp.values_abs, c );
        trimFront( tp.values_re, c );
        trimFront( tp.values_im, c );
        trimFront( tp.values_arg, c );
    }
}

void TrackedPointsWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    syncSpectral( ctx );
    EditorChrome chrome;
    chrome.actions.push_back( { "tev_spectrum", Icon::kSpectrum, "Spectrum", "Open the spectral analysis editor for the tracked points",
                                show_fft_, [this] { show_fft_ = !show_fft_; } } );
    setEditorChrome( std::move( chrome ) );
    beginWindow( ctx, kTimeEvolutionWindowId, &open, 0, WindowSize::Medium );

    auto& points = ctx.tracked_points.points;
    renderToolbar( ctx );

    if ( points.empty() ) {
        if ( ctx.hasSolver() )
            (void)emptyState( ICON_LOCATION_DOT, "No points tracked yet. Right-click a 2D matrix view to track a point; "
                                                 "its time series is plotted here." );
        else if ( emptyState( ICON_LOCATION_DOT, "No run yet. Launch the configured run, then right-click a 2D matrix view "
                                                 "to track a point; its time series is plotted here.", "Launch" ) )
            ctx.windows.setup.requestLaunch( ctx );
        endWindow();
        return;
    }

    renderPointList( ctx );

    {
        const float max_h = std::max( 80.f, ImGui::GetContentRegionAvail().y - 80.f );
        float       top   = ( list_h_ > 0.f ) ? list_h_ : list_h_effective_;
        if ( draggableSplitterV( "##tev_split", top, 40.f, max_h ) ) list_h_ = top;
    }

    std::vector<int> active;
    for ( int i = 0; i < (int)points.size(); ++i )
        if ( points[i].enabled && !points[i].values_abs.empty() )
            active.push_back( i );

    if ( active.empty() ) {
        (void)emptyState( ICON_EYE_SLASH, "All tracked points are hidden or have no samples yet. Switch a point on above, "
                                          "or wait for the first sample." );
        endWindow();
        return;
    }

    renderPlots( ctx, active );
    endWindow();
}

void TrackedPointsWindow::renderToolbar( GuiContext& ctx ) {
    auto& points   = ctx.tracked_points.points;
    int&  max_hist = ctx.tracked_points.max_hist;

    auto body_view = [&]() {
        (void)labeledSwitch( "All points in one graph", overlay_mode_, "##tev_ovl",
                             "On: every point shares one graph. Off: one graph per point, each with its own scale." );
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Follow newest" );
        ImGui::SameLine();
        (void)autoscaleButtons( "##tev_as_ts", autoscale_ts_ );
    };

    auto body_manage = [&]() {
        if ( ghostButton( "Clear history##tev_clrh" ) ) {
            auto lock = ctx.solver_ctl.displayLock();
            for ( auto& tp : points ) {
                if ( auto* eng = ctx.analysisEngine() ) eng->clearPointHistory( tp.engine_idx );
                tp.times.clear();
                tp.values_abs.clear();
                tp.values_re.clear();
                tp.values_im.clear();
                tp.values_arg.clear();
                tp.engine_version = 0;
            }
            fft_ui_.cache.clear();
        }
        attachTooltip( "Empty every point's recorded history but keep the points\n"
                       "(useful after a parameter change invalidates the transient)" );
        bool any_collapsed = false;
        for ( const auto& tp : points )
            if ( !tp.expanded ) { any_collapsed = true; break; }
        if ( ghostButton( any_collapsed ? "Expand all cards##tev_xpa" : "Collapse all cards##tev_xpa" ) )
            for ( auto& tp : points ) tp.expanded = any_collapsed;
        if ( dangerButton( ICON_XMARK "  Remove all points##tev_clr" ) ) {
            points.clear();
            fft_ui_.cache.clear();
        }
        attachTooltip( "Remove every tracked point" );
    };

    auto body_export = [&]() {
        if ( ghostButton( ICON_DOWNLOAD "  Export CSV##tev_exp" ) && !points.empty() ) {
            const std::string dir = exportDir( ctx.system(), ExportKind::Csv );
            ScopedSolverPause pause( ctx.solver_ctl );
            auto lock = ctx.solver_ctl.displayLock();
            int written = 0;
            if ( auto* eng = ctx.analysisEngine() )
                for ( const auto& tp : points )
                    if ( tp.enabled && !eng->writePointFile( tp.engine_idx, PointFile::Series, dir ).empty() ) ++written;
            last_export_.set( written > 0 ? ( "Saved " + std::to_string( written ) + " file(s) to " + dir )
                : ( "ERROR: nothing written to " + dir ) );
        }
        attachTooltip( "Write each enabled point's time series to its own CSV (the engine's _series file)" );
        last_export_.draw();
    };

    auto body_buffer = [&]() {
        HistoryWindowControl h{ hist_window_, max_hist };
        const int old_max = max_hist;
        if ( historyWindowRow( "##tev_win", h ) ) {
            hist_window_ = h.window;
            markSpectralEdited( false );
            ctx.tracked_points.setMaxHist( ctx, h.max );
            if ( h.max < old_max )
                trimHistoryLocked( ctx, h.max );
            autoscale_ts_.x = autoscale_ts_.y = true;
        }
        ImGui::TextDisabled( "%s", bufferReadout( points, hist_window_, max_hist ).c_str() );
        sectionHeader( "Next tracked point" );
        auto& ns = ctx.tracked_points.new_spec;
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Component" );
        ImGui::SameLine();
        (void)trackComponentCombo( "##tev_new_comp", ns.comp );
        attachTooltip( "`comp`: the component of the next tracked point that its spectrum is taken from." );
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "CSV suffix" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( Layout::fieldMd() );
        (void)ImGui::InputTextWithHint( "##tev_new_out", "out", &ns.out_suffix );
        attachTooltip( "`out`: file-name suffix of the next tracked point's CSVs." );
    };

    windowToolbarBegin();
    toolbarPopover( "view", ICON_EYE, "View", body_view );
    toolbarPopover( "manage", ICON_NODES, "Points", body_manage, ToolbarSide::Left, "Clear, collapse or remove the tracked points" );
    toolbarPopover( "buffer", ICON_CROP, "Buffer", body_buffer, ToolbarSide::Left,
                    "How many samples are shown and kept, and the defaults of new points" );
    toolbarPopover( "export", ICON_DOWNLOAD, "Export", body_export, ToolbarSide::Right );
    windowToolbarEnd();
}

void TrackedPointsWindow::plotPointSeries( const TrackedPoint& tp, bool use_point_color, const std::string& name ) {
    auto tv = lastN( tp.times, hist_window_ );
    const int n = (int)tv.size();
    if ( n < 1 ) return;

    std::vector<float> wfn_prev;
    if ( smooth_preview_ )
        buildWindowFn( wfn_prev, n, spectral_cfg_.window_fn_type, spectral_cfg_.window_fn_sigma,
                       spectral_cfg_.window_fn_power );
    const auto applyWin = [&]( std::vector<float>& v ) {
        for ( int i = 0; i < (int)v.size() && i < (int)wfn_prev.size(); ++i ) v[i] *= wfn_prev[i];
    };
    const auto plotComp = [&]( const std::vector<float>& yv, const CompInfo& ci ) {
        if ( (int)yv.size() < n ) return;
        ImPlotSpec s;
        if ( use_point_color ) {
            s.LineColor = Theme::withAlpha( tp.color, 0.9f );
            const std::string lbl = name + " " + ci.suffix;
            ImPlot::PlotLine( lbl.c_str(), tv.data(), yv.data(), n, s );
        } else {
            s.LineColor = Theme::withAlpha( ci.col, 0.9f );
            ImPlot::PlotLine( ci.suffix, tv.data(), yv.data(), n, s );
        }
    };

    if ( tp.showAbs() ) { auto v = lastN( tp.values_abs, hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[0] ); }
    if ( tp.showAbs2() ) {
        auto v = lastN( tp.values_abs, hist_window_ );
        for ( auto& x : v ) x *= x;
        applyWin( v );
        plotComp( v, standardComponents()[1] );
    }
    if ( tp.showRe()  ) { auto v = lastN( tp.values_re,  hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[2] ); }
    if ( tp.showIm()  ) { auto v = lastN( tp.values_im,  hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[3] ); }
    if ( tp.showArg() ) { auto v = lastN( tp.values_arg, hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[4] ); }
}

void TrackedPointsWindow::renderPlots( GuiContext& ctx, const std::vector<int>& active ) {
    auto& points = ctx.tracked_points.points;
    ts_hovered = false;
    const float ts_height = std::max( 80.f, ImGui::GetContentRegionAvail().y - 4.f );
    const std::string time_label = axisLabel( "Time", Unit::Kind::Time );

    if ( overlay_mode_ ) {
        if ( !ImPlot::BeginPlot( "##tev_ts", ImVec2( -1.f, ts_height ) ) ) return;
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( autoscale_ts_, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, time_label.c_str(), xf );
        ImPlot::SetupAxis( ImAxis_Y1, "Value", yf );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3g" );
        if ( ImPlot::IsPlotHovered() ) ts_hovered = true;
        for ( int idx : active )
            plotPointSeries( points[idx], true, pointDisplayName( ctx, points[idx] ) );
        breakFollowOnInteraction( autoscale_ts_ );
        ImPlot::EndPlot();
        return;
    }

    const int   n_active = (int)active.size();
    const float each_ts  = std::max( 60.f, ts_height / (float)n_active - 4.f );
    for ( int idx : active ) {
        const auto& tp = points[idx];
        ImGui::PushID( idx );
        char plt_id[32];
        std::snprintf( plt_id, sizeof( plt_id ), "##tev_ind_%d", idx );
        if ( ImPlot::BeginPlot( plt_id, ImVec2( -1.f, each_ts ) ) ) {
            ImPlotAxisFlags xf = 0, yf = 0;
            applyAxisFollow( autoscale_ts_, xf, yf );
            ImPlot::SetupAxis( ImAxis_X1, time_label.c_str(), xf );
            ImPlot::SetupAxis( ImAxis_Y1, tp.label.c_str(), yf );
            ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3g" );
            if ( ImPlot::IsPlotHovered() ) ts_hovered = true;
            plotPointSeries( tp, false, {} );
            breakFollowOnInteraction( autoscale_ts_ );
            ImPlot::EndPlot();
        }
        ImGui::PopID();
    }
}

void TrackedPointsWindow::renderPointList( GuiContext& ctx ) {
    auto& points = ctx.tracked_points.points;

    const float avail_y = ImGui::GetContentRegionAvail().y;
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, ImVec2( 6.f, 2.f ) );
    const float frame_h = ImGui::GetFrameHeightWithSpacing();
    const float text_h  = ImGui::GetTextLineHeightWithSpacing();
    const float pad_y   = 2.f * ImGui::GetStyle().WindowPadding.y;
    float       needed  = pad_y;
    for ( const auto& tp : points )
        needed += tp.expanded ? ( 4.f * frame_h + text_h ) : frame_h;
    const float max_h  = std::max( frame_h + pad_y, std::min( avail_y * 0.50f, avail_y - 80.f ) );
    const float auto_h = std::clamp( needed, frame_h + pad_y, max_h );
    const float list_h = ( list_h_ > 0.f ) ? std::clamp( list_h_, frame_h + pad_y, max_h ) : auto_h;
    list_h_effective_  = list_h;

    ImGui::BeginChild( "##tev_points", ImVec2( 0.f, list_h ), ImGuiChildFlags_Border );

    int to_delete = -1;
    for ( int i = 0; i < (int)points.size(); ++i ) {
        auto& tp = points[i];
        ImGui::PushID( i );
        if ( ctx.tracked_points.focus_point_request == i ) {
            tp.expanded     = true;
            tp.flash_frames = 30;
            ImGui::SetScrollHereY( 0.5f );
        }
        renderPointRow( ctx, i, frame_h, to_delete );
        if ( tp.expanded ) renderPointDetails( ctx, tp );
        if ( tp.flash_frames > 0 ) --tp.flash_frames;
        ImGui::PopID();
    }
    if ( to_delete >= 0 ) removePoint( ctx, to_delete );

    ctx.tracked_points.focus_point_request = -1;

    ImGui::PopStyleVar();
    ImGui::EndChild();
}

void TrackedPointsWindow::renderPointRow( GuiContext& ctx, int i, float row_h, int& to_delete ) {
    auto& points = ctx.tracked_points.points;
    auto& tp     = points[(std::size_t)i];

    const ImVec2 rmin   = ImGui::GetCursorScreenPos();
    const float  card_w = ImGui::GetContentRegionAvail().x;
    const ImU32  bg     = ImGui::ColorConvertFloat4ToU32( Theme::withAlpha( tp.color, 0.09f ) );
    ImGui::GetWindowDrawList()->AddRectFilled( rmin, ImVec2( rmin.x + card_w, rmin.y + row_h ), bg );
    if ( tp.flash_frames > 0 )
        ImGui::GetWindowDrawList()->AddRect(
            rmin, ImVec2( rmin.x + card_w, rmin.y + row_h ),
            ImGui::ColorConvertFloat4ToU32( Theme::warning() ), 0.f, 0, 2.f );

    if ( ImGui::ArrowButton( "##tev_caret", tp.expanded ? ImGuiDir_Down : ImGuiDir_Right ) )
        tp.expanded = !tp.expanded;
    ImGui::SameLine();
    const bool en_changed = switchControl( "##tev_en", tp.enabled );
    if ( en_changed && ImGui::GetIO().KeyAlt ) {
        if ( tp.enabled ) { for ( auto& o : points ) o.enabled = ( &o == &tp ); }
        else              { for ( auto& o : points ) o.enabled = true; }
    }
    attachTooltip( "Show this point's series. Alt-click: solo this point\n"
                   "(alt-click again to restore all)" );
    ImGui::SameLine();
    pointColorEdit( "##tpc", tp );
    ImGui::SameLine();

    const float spacing    = ImGui::GetStyle().ItemSpacing.x;
    const float btn_w      = ImGui::GetFrameHeight();
    const float chips_w    = componentToggleRowWidth( kTsMaskAll );
    const float pre_label  = ImGui::GetCursorPos().x;
    const float actions_w  = 2.f * btn_w + 2.f * spacing;
    const bool  show_chips = !tp.expanded && card_w - pre_label - actions_w - chips_w - spacing >= Layout::px( 90.f );
    const float trailing_w = actions_w + ( show_chips ? chips_w + spacing : 0.f );
    const float label_w    = std::max( 20.f, card_w - pre_label - trailing_w );
    ImGui::TextUnformatted( ellipsize( tp.label, label_w ).c_str() );
    attachTooltip( "%s\n\nx=%.3f  y=%.3f  col=%d  row=%d\n%s\n\nRight-click for options",
                   tp.label.c_str(), (double)tp.x_phys, (double)tp.y_phys,
                   tp.col, tp.row, tp.is_complex ? "complex matrix" : "real matrix" );
    renderPointContextMenu( ctx, i, to_delete );

    ImGui::SameLine( pre_label + label_w );
    if ( show_chips ) {
        (void)componentToggleRow( "##tc", tp.ts_mask, kTsMaskAll );
        ImGui::SameLine();
    }
    if ( buttonIcon( "##tev_show", ICON_LOCATION_DOT, "Show on matrix: focus the Matrix View panel showing this point and centre on the pixel", false, true ) )
        centrePanelOnPoint( ctx, tp, true );
    ImGui::SameLine();
    if ( dangerButton( ICON_XMARK "##tev_del", ImVec2( btn_w, 0.f ) ) ) to_delete = i;
    attachTooltip( "Remove this point" );
}

void TrackedPointsWindow::renderPointContextMenu( GuiContext& ctx, int i, int& to_delete ) {
    auto& points = ctx.tracked_points.points;
    auto& tp     = points[(std::size_t)i];
    if ( !ImGui::BeginPopupContextItem( "##tp_ctx" ) ) return;

    if ( ImGui::MenuItem( "Rename..." ) ) {
        rename_idx_ = i;
        std::strncpy( rename_buf_, tp.label.c_str(), sizeof( rename_buf_ ) - 1 );
        rename_buf_[sizeof( rename_buf_ ) - 1] = '\0';
        ImGui::OpenPopup( "Rename Point##tp_ren" );
    }
    if ( ImGui::MenuItem( "Delete" ) )
        to_delete = i;
    if ( ImGui::MenuItem( "Go to pixel" ) )
        centrePanelOnPoint( ctx, tp, false );
    ImGui::EndPopup();

    if ( rename_idx_ == i && ImGui::BeginPopupModal( "Rename Point##tp_ren", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) ) {
        ImGui::SetNextItemWidth( Layout::fieldXxl() );
        ImGui::InputText( "##renin", rename_buf_, sizeof( rename_buf_ ) );
        if ( accentButton( "OK##ren_ok" ) ) {
            points[rename_idx_].label = rename_buf_;
            rename_idx_ = -1;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if ( ghostButton( "Cancel##ren_can" ) ) {
            rename_idx_ = -1;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
}

void TrackedPointsWindow::renderPointDetails( GuiContext& ctx, TrackedPoint& tp ) {
    ImGui::Indent( 22.f );
    const auto compLabel = []( const char* text ) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled( "%s", text );
        ImGui::SameLine();
    };
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    compLabel( "Series" );
    (void)componentToggleRow( "##tc_full", tp.ts_mask, kTsMaskAll );
    const unsigned allowed = tp.is_complex
        ? (unsigned)( CompAbs | CompAbs2 | CompRe | CompIm | CompArg | CompZ )
        : kTsMaskAll;
    sameLineOrWrapWidth( ImGui::CalcTextSize( "FFT" ).x + spacing + componentToggleRowWidth( allowed ) );
    compLabel( "FFT" );
    (void)componentToggleRow( "##fft_full", tp.fft_mask, allowed );
    if ( !tp.times.empty() )
        ImGui::TextDisabled( "%d samples, t = %.1f \xe2\x80\xa6 %.1f ps",
                             (int)tp.times.size(), (double)tp.times.front(), (double)tp.times.back() );
    ImGui::Unindent( 22.f );
}

void TrackedPointsWindow::removePoint( GuiContext& ctx, int index ) {
    auto& points = ctx.tracked_points.points;
    const int removed_idx = points[(std::size_t)index].engine_idx;
    if ( auto* eng = ctx.analysisEngine() ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        if ( eng->removePoint( removed_idx ) )
            for ( auto& tp : points )
                if ( tp.engine_idx > removed_idx ) --tp.engine_idx;
    }
    points.erase( points.begin() + index );
}

}

#endif
