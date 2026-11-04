#ifdef SFML_RENDER

#include "gui/windows/tracked_points_window.hpp"

#include <algorithm>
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
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/tracked_points.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Analysis;

namespace {

// Time-series components are the five magnitudes (no CompZ — that is an FFT
// input only).
constexpr unsigned kTsMaskAll = CompAbs | CompAbs2 | CompRe | CompIm | CompArg;

// Δf / f_max / sample-count readout for the buffer row.
// Δt = mean sample spacing of the first enabled point; Δf = 1/(N·Δt);
// f_max = 1/(2·Δt) (Nyquist). Guards n < 2 and a zero span. Also reports the
// total footprint of every stored array (time series, peak tracks and scatter
// deques) in MB, so the user can estimate the RAM the tracking costs.
std::size_t trackedBytes( const std::vector<TrackedPoint>& points ) {
    std::size_t n = 0;
    constexpr std::size_t kF = sizeof( float );
    for ( const auto& tp : points ) {
        n += tp.times.size() * kF;
        n += tp.values_abs.size() * kF;
        n += tp.values_re.size() * kF;
        n += tp.values_im.size() * kF;
        n += tp.values_arg.size() * kF;
        for ( const auto& tr : tp.peak_tracks )
            n += ( tr.t.size() + tr.freq.size() + tr.amp.size() + tr.fwhm.size() +
                   tr.q.size() + tr.rel_power.size() ) * kF;
        n += ( tp.scat_t.size() + tp.scat_freq.size() + tp.scat_amp.size() +
               tp.scat_fwhm.size() + tp.scat_q.size() + tp.scat_rel_power.size() ) * kF;
    }
    return n;
}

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
    char buf[256];
    std::snprintf( buf, sizeof( buf ),
                   "\xce\x94""f = %.3e 1/ps  \xc2\xb7  f_max = %.3e 1/ps  \xc2\xb7  %s",
                   (double)( 1.f / ( (float)N * mean_dt ) ),
                   (double)( 0.5f / mean_dt ),
                   bufferMemoryText( (size_t)n_avail, bytes, cap ).c_str() );
    return buf;
}

} // namespace

void TrackedPointsWindow::trimHistoryLocked( GuiContext& ctx, int cap ) {
    // sample() also caps on push, but a paused solver would leave the oversized
    // deques until the next push — a buffer reduction must trim now.
    auto lock = ctx.solver_ctl.displayLock();
    const size_t c = (size_t)std::max( 10, cap );
    for ( auto& tp : ctx.tracked_points.points ) {
        trimFront( tp.times, c );
        trimFront( tp.values_abs, c );
        trimFront( tp.values_re, c );
        trimFront( tp.values_im, c );
        trimFront( tp.values_arg, c );
        for ( auto& tr : tp.peak_tracks ) {
            trimFront( tr.t, c );
            trimFront( tr.freq, c );
            trimFront( tr.amp, c );
            trimFront( tr.fwhm, c );
            trimFront( tr.q, c );
            trimFront( tr.rel_power, c );
        }
        trimFront( tp.scat_t, c );
        trimFront( tp.scat_freq, c );
        trimFront( tp.scat_amp, c );
        trimFront( tp.scat_fwhm, c );
        trimFront( tp.scat_q, c );
        trimFront( tp.scat_rel_power, c );
    }
}

void TrackedPointsWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 720, 580 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, kTimeEvolutionWindowId, &open );

    auto& points   = ctx.tracked_points.points;
    int&  max_hist = ctx.tracked_points.max_hist;

    // --- group bodies (shared by the bubble/card toolbar) -------------------
    auto body_view = [&]() {
        (void)toggleChip( "FFT##tev_fft", show_fft_, Theme::accent() );
        attachTooltip( "Open the spectral analysis window for the tracked points." );
        ImGui::SameLine();
        (void)autoscaleButtons( "##tev_as_ts", autoscale_ts_ );
    };

    auto body_points = [&]() {
        (void)toggleChip( "Overlay##tev_ovl", overlay_mode_, Theme::accent() );
        attachTooltip( "All points in one graph (on) vs individual graphs per point (off)" );
        ImGui::SameLine();
        if ( dangerButton( ICON_XMARK "  Clear All##tev_clr" ) ) {
            points.clear();
            fft_ui_.cache.clear();
        }
        attachTooltip( "Remove every tracked point" );
        ImGui::SameLine();
        if ( ghostButton( "Clear history##tev_clrh" ) ) {
            auto lock = ctx.solver_ctl.displayLock();
            for ( auto& tp : points ) {
                tp.times.clear();
                tp.values_abs.clear();
                tp.values_re.clear();
                tp.values_im.clear();
                tp.values_arg.clear();
                for ( auto& tr : tp.peak_tracks ) {
                    tr.t.clear(); tr.freq.clear(); tr.amp.clear();
                    tr.fwhm.clear(); tr.q.clear(); tr.rel_power.clear();
                    tr.gap = 0; tr.dropped = false;
                }
                tp.scat_t.clear(); tp.scat_freq.clear(); tp.scat_amp.clear();
                tp.scat_fwhm.clear(); tp.scat_q.clear(); tp.scat_rel_power.clear();
            }
            fft_ui_.cache.clear(); // cached spectra refer to the cleared window
        }
        attachTooltip( "Empty every point's recorded history but keep the points\n"
                       "(useful after a parameter change invalidates the transient)" );
        ImGui::SameLine();
        {
            bool any_collapsed = false;
            for ( const auto& tp : points )
                if ( !tp.expanded ) { any_collapsed = true; break; }
            if ( ghostButton( any_collapsed ? "Expand all##tev_xpa" : "Collapse all##tev_xpa" ) )
                for ( auto& tp : points ) tp.expanded = any_collapsed;
            attachTooltip( any_collapsed ? "Expand every point card" : "Collapse every point card" );
        }
    };

    auto body_export = [&]() {
        if ( ghostButton( ICON_DOWNLOAD "  Export CSV##tev_exp" ) && !points.empty() ) {
            const std::string dir = exportDir( ctx.system(), ExportKind::Csv );
            const std::string path = uniqueExportPath( dir,
                exportFileName( "Time Evolution", "tracked", (double)ctx.system().p.t, "series", "csv" ) );
            ScopedSolverPause pause( ctx.solver_ctl );
            last_export_age_ = 0.f;
            last_export_ = exportCsv( ctx, path ) ? ( "Saved: " + path )
                                                  : ( "ERROR: could not write " + path );
        }
        attachTooltip( "Write all enabled point time series to CSV" );
        exportStatusLine( last_export_, last_export_age_ );
    };

    auto body_buffer = [&]() {
        HistoryWindowControl h{ hist_window_, max_hist };
        const int old_max = max_hist;
        // Fixed slider width (not the greedy full-width default) so the Buffer
        // card stays compact and the toolbar remains one uniform-height row.
        if ( historyWindowRow( "##tev_win", h, 220.f ) ) {
            hist_window_ = h.window;
            // Propagate the cap to the store so the backend keeps that many.
            ctx.tracked_points.setMaxHist( ctx, h.max );
            if ( h.max < old_max )
                trimHistoryLocked( ctx, h.max );
            autoscale_ts_.x = autoscale_ts_.y = true; // re-follow after a window change
        }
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
    item( "View", &card_view_, ICON_EYE, "View##bb_view", body_view );
    item( "Points", &card_points_, ICON_NODES, "Points##bb_points", body_points );
    item( "Buffer", &card_buffer_, ICON_CROP, "Buffer##bb_buffer", body_buffer );
    item( "Export", &card_export_, ICON_DOWNLOAD, "Export##bb_export", body_export );
    toolbarBubbleBarEnd();

    // Δf/f_max/memory readout under the toolbar (not inside the Buffer card: a
    // second line there would make that card taller than its neighbours).
    ImGui::TextDisabled( "%s", bufferReadout( points, hist_window_, max_hist ).c_str() );

    ImGui::Separator();

    if ( points.empty() ) {
        ImGui::TextDisabled( "No points tracked yet. Right-click a 2D image view to start." );
        endWindow();
        return;
    }

    renderPointList( ctx );

    // Draggable divider between the point list and the time-series plots. The
    // first drag seeds from the auto-fit height the list was last drawn at.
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
        ImGui::TextDisabled( "All tracked points are disabled or have no data yet." );
        endWindow();
        return;
    }

    auto sliceAbs2 = [&]( const TrackedPoint& tp ) {
        auto v = lastN( tp.values_abs, hist_window_ );
        for ( auto& x : v ) x *= x;
        return v;
    };
    auto shortName = [&]( const TrackedPoint& tp ) -> std::string {
        const std::string& mat = ctx.matrices.validIndex( tp.matrix_idx )
                                     ? ctx.matrices[tp.matrix_idx].label
                                     : std::string( "?" );
        char buf[64];
        std::snprintf( buf, sizeof( buf ), "%s(%d,%d)", mat.c_str(), tp.col, tp.row );
        return buf;
    };

    ts_hovered = false;
    const float ts_height = std::max( 80.f, ImGui::GetContentRegionAvail().y - 4.f );

    // Plot every visible time-series component of one point. The time vector
    // and optional preview window are rebuilt per point.
    auto plotPointSeries = [&]( const TrackedPoint& tp, bool use_point_color, const std::string& sn ) {
        auto tv = lastN( tp.times, hist_window_ );
        const int n = (int)tv.size();
        if ( n < 1 ) return;

        std::vector<float> wfn_prev;
        if ( smooth_preview_ && n > 0 )
            buildWindowFn( wfn_prev, n, window_fn_type_, window_fn_sigma_, window_fn_power_ );
        auto applyWin = [&]( std::vector<float>& v ) {
            for ( int i = 0; i < (int)v.size() && i < (int)wfn_prev.size(); ++i ) v[i] *= wfn_prev[i];
        };

        auto plotComp = [&]( const std::vector<float>& yv, const CompInfo& ci ) {
            if ( (int)yv.size() < n ) return;
            ImPlotSpec _s;
            if ( use_point_color ) {
                _s.LineColor = ImVec4( tp.color.x, tp.color.y, tp.color.z, 0.9f );
                std::string lbl = sn + " " + ci.suffix;
                ImPlot::PlotLine( lbl.c_str(), tv.data(), yv.data(), n, _s );
            } else {
                _s.LineColor = ImVec4( ci.col.x, ci.col.y, ci.col.z, 0.9f );
                ImPlot::PlotLine( ci.suffix, tv.data(), yv.data(), n, _s );
            }
        };

        if ( tp.showAbs()  ) { auto v = lastN( tp.values_abs, hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[0] ); }
        if ( tp.showAbs2() ) { auto v = sliceAbs2( tp );                       applyWin( v ); plotComp( v, standardComponents()[1] ); }
        if ( tp.showRe()   ) { auto v = lastN( tp.values_re,  hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[2] ); }
        if ( tp.showIm()   ) { auto v = lastN( tp.values_im,  hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[3] ); }
        if ( tp.showArg()  ) { auto v = lastN( tp.values_arg, hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[4] ); }
    };

    if ( overlay_mode_ ) {
        if ( ImPlot::BeginPlot( "##tev_ts", ImVec2( -1.f, ts_height ) ) ) {
            ImPlotAxisFlags xf = 0, yf = 0;
            applyAxisFollow( autoscale_ts_, xf, yf );
            ImPlot::SetupAxis( ImAxis_X1, "Time (ps)", xf );
            ImPlot::SetupAxis( ImAxis_Y1, "Value", yf );
            ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3e" );
            if ( ImPlot::IsPlotHovered() ) ts_hovered = true;

            for ( int idx : active )
                plotPointSeries( points[idx], true, shortName( points[idx] ) );
            breakFollowOnInteraction( autoscale_ts_ );
            ImPlot::EndPlot();
        }
    } else {
        // Individual mode: one plot per point.
        const int   n_active = (int)active.size();
        const float each_ts  = std::max( 60.f, ts_height / (float)n_active - 4.f );

        for ( int pi = 0; pi < n_active; ++pi ) {
            const int idx = active[pi];
            auto& tp      = points[idx];

            ImGui::PushID( idx );

            char plt_id[32]; std::snprintf( plt_id, sizeof( plt_id ), "##tev_ind_%d", idx );
            if ( ImPlot::BeginPlot( plt_id, ImVec2( -1.f, each_ts ) ) ) {
                ImPlotAxisFlags xf = 0, yf = 0;
                applyAxisFollow( autoscale_ts_, xf, yf );
                ImPlot::SetupAxis( ImAxis_X1, "Time (ps)", xf );
                ImPlot::SetupAxis( ImAxis_Y1, tp.label.c_str(), yf );
                ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3e" );
                if ( ImPlot::IsPlotHovered() ) ts_hovered = true;

                plotPointSeries( tp, false, {} );
                breakFollowOnInteraction( autoscale_ts_ );
                ImPlot::EndPlot();
            }

            ImGui::PopID();
        }
    }

    endWindow();
}

bool TrackedPointsWindow::exportCsv( GuiContext& ctx, const std::string& path ) {
    auto& points = ctx.tracked_points.points;

    auto fmt = []( double v ) {
        char b[48];
        std::snprintf( b, sizeof( b ), "%g", v );
        return std::string( b );
    };

    std::vector<std::string> header{ "time_ps" };
    for ( auto& tp : points )
        if ( tp.enabled ) {
            header.push_back( tp.label + "_abs" );
            header.push_back( tp.label + "_re" );
            header.push_back( tp.label + "_im" );
            header.push_back( tp.label + "_arg" );
        }

    size_t min_len = 0;
    for ( auto& tp : points )
        if ( tp.enabled && !tp.times.empty() )
            min_len = ( min_len == 0 ) ? tp.times.size()
                                       : std::min( min_len, tp.times.size() );
    const TrackedPoint* ref = nullptr;
    for ( auto& tp : points ) if ( tp.enabled && !tp.times.empty() ) { ref = &tp; break; }

    std::vector<std::vector<std::string>> rows;
    rows.reserve( min_len );
    for ( size_t i = 0; i < min_len; ++i ) {
        std::vector<std::string> row{ fmt( ref ? (double)ref->times[i] : (double)i ) };
        for ( auto& tp : points ) {
            if ( !tp.enabled ) continue;
            if ( i < tp.times.size() ) {
                row.push_back( fmt( (double)tp.values_abs[i] ) );
                row.push_back( fmt( (double)tp.values_re[i] ) );
                row.push_back( fmt( (double)tp.values_im[i] ) );
                row.push_back( fmt( (double)tp.values_arg[i] ) );
            }
        }
        rows.push_back( std::move( row ) );
    }
    return writeCsvFile( path, header, rows );
}

void TrackedPointsWindow::renderPointList( GuiContext& ctx ) {
    auto& points = ctx.tracked_points.points;

    // Scrollable card list. By default it grows to fit its entries (capped so
    // the time-series plot below keeps room); once the user drags the divider
    // below the list, list_h_ holds that height instead.
    const float avail_y = ImGui::GetContentRegionAvail().y;
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, ImVec2( 6.f, 2.f ) );
    // Rows are widget rows (frame height), not text rows — estimating with text
    // height clipped the last card. Collapsed card: one header row; expanded:
    // header + Series + FFT + color/button rows + the samples text line.
    const float frame_h = ImGui::GetFrameHeightWithSpacing();
    const float text_h  = ImGui::GetTextLineHeightWithSpacing();
    const float row_h   = frame_h;                                  // header card row height
    const float pad_y   = 2.f * ImGui::GetStyle().WindowPadding.y;  // child frame padding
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

        // "Jump To" from a matrix-view crosshair: expand the card, scroll it to
        // the middle of the list and flash its border.
        if ( ctx.tracked_points.focus_point_request == i ) {
            tp.expanded     = true;
            tp.flash_frames = 30;
            ImGui::SetScrollHereY( 0.5f );
        }

        // Card background for the header line — drawn first so the text sits on
        // top. A faint tint of the point's colour makes several cards scannable.
        const ImVec2 rmin   = ImGui::GetCursorScreenPos();
        const float  card_w = ImGui::GetContentRegionAvail().x;
        const ImU32  bg     = ImGui::ColorConvertFloat4ToU32(
            ImVec4( tp.color.x, tp.color.y, tp.color.z, 0.09f ) );
        ImGui::GetWindowDrawList()->AddRectFilled( rmin, ImVec2( rmin.x + card_w, rmin.y + row_h ), bg );
        if ( tp.flash_frames > 0 )
            ImGui::GetWindowDrawList()->AddRect(
                rmin, ImVec2( rmin.x + card_w, rmin.y + row_h ),
                ImGui::ColorConvertFloat4ToU32( Theme::warning() ), 0.f, 0, 2.f );

        if ( ImGui::ArrowButton( "##tev_caret", tp.expanded ? ImGuiDir_Down : ImGuiDir_Right ) )
            tp.expanded = !tp.expanded;
        ImGui::SameLine();
        const bool en_changed = toggleChip( "##tev_en", tp.enabled, Theme::accent() );
        if ( en_changed && ImGui::GetIO().KeyAlt ) {
            // Solo: alt-click a point on → only it stays enabled; alt-click it
            // (or any point) off again → all restored.
            if ( tp.enabled ) { for ( auto& o : points ) o.enabled = ( &o == &tp ); }
            else              { for ( auto& o : points ) o.enabled = true; }
        }
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Show this point's series. Alt-click: solo this point\n"
                               "(alt-click again to restore all)" );
        ImGui::SameLine();
        // The colour swatch lives in the header only while collapsed; when
        // expanded it moves into the detail row, so there is exactly one picker.
        if ( !tp.expanded ) {
            float cw[4] = { tp.color.x, tp.color.y, tp.color.z, tp.color.w };
            if ( ImGui::ColorEdit4( "##tpc", cw,
                    ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel |
                    ImGuiColorEditFlags_NoTooltip ) )
                tp.color = ImVec4( cw[0], cw[1], cw[2], cw[3] );
            ImGui::SameLine();
        }

        // Label, truncated to the space left before the trailing controls.
        // pop_back removes bytes; back up to a character boundary afterwards so
        // a multi-byte glyph (e.g. t₀) is never split. The pre-label items
        // (caret/check/swatch) have already consumed `pre_label` px of the card,
        // so the label and the trailing controls together exactly fill the
        // remaining width. Expanded cards hide the compact picker (the full
        // Series row replaces it), so they only reserve the delete button.
        const float pre_label  = ImGui::GetCursorPos().x;
        const float trailing_w = tp.expanded ? 40.f
                                             : 235.f; // compact (5 × ~35 px) + delete
        const float label_w    = std::max( 20.f, card_w - pre_label - trailing_w );
        std::string lbl = tp.label;
        while ( !lbl.empty() && ImGui::CalcTextSize( lbl.c_str() ).x > label_w )
            lbl.pop_back();
        while ( !lbl.empty() ) {
            const unsigned char c = (unsigned char)lbl.back();
            if ( c < 0x80 || c >= 0xC0 ) break; // ASCII or lead byte → boundary
            lbl.pop_back();
        }
        if ( lbl != tp.label ) lbl += "\xe2\x80\xa6";
        ImGui::TextUnformatted( lbl.c_str() );
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "%s\n\nx=%.3f  y=%.3f  col=%d  row=%d\n%s\n\nRight-click for options",
                               tp.label.c_str(), (double)tp.x_phys, (double)tp.y_phys,
                               tp.col, tp.row, tp.is_complex ? "complex matrix" : "real matrix" );

        if ( ImGui::BeginPopupContextItem( "##tp_ctx" ) ) {
            if ( ImGui::MenuItem( "Rename..." ) ) {
                rename_idx_ = i;
                std::strncpy( rename_buf_, tp.label.c_str(), sizeof( rename_buf_ ) - 1 );
                rename_buf_[sizeof( rename_buf_ ) - 1] = '\0';
                ImGui::OpenPopup( "Rename Point##tp_ren" );
            }
            if ( ImGui::MenuItem( "Delete" ) )
                to_delete = i;
            if ( ImGui::MenuItem( "Go to pixel" ) ) {
                // Focus the first panel that shows the matrix this point is from
                for ( auto& pan : ctx.panels.panels ) {
                    if ( pan.selected == tp.matrix_idx && pan.image.width > 0 && pan.image.height > 0 ) {
                        const float u = ( tp.col + 0.5f ) / (float)pan.image.width;
                        const float v = rowToScreenV( tp.row, pan.image.height ); // y-up image
                        const float uv_sz = std::min( 1.0f / pan.zoom_scale, 1.0f );
                        pan.pan_u = std::clamp( u - uv_sz * 0.5f, 0.0f, 1.0f - uv_sz );
                        pan.pan_v = std::clamp( v - uv_sz * 0.5f, 0.0f, 1.0f - uv_sz );
                        break;
                    }
                }
            }
            ImGui::EndPopup();

            // Rename popup (opened above)
            if ( rename_idx_ == i && ImGui::BeginPopupModal( "Rename Point##tp_ren", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) ) {
                ImGui::SetNextItemWidth( 280.f );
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

        // Right-aligned compact component toggles + delete. The compact picker is
        // hidden while expanded: its full Series counterpart below covers the same
        // selection, so showing both would be redundant.
        ImGui::SameLine( pre_label + label_w );
        if ( !tp.expanded ) {
            (void)componentToggleRowCompact( "##tc", tp.ts_mask, kTsMaskAll );
            ImGui::SameLine();
        }
        if ( dangerButton( ICON_XMARK "##tev_del" ) ) to_delete = i;

        if ( tp.expanded ) {
            ImGui::Indent( 22.f );
            // One tidy row: Series picker, FFT picker, colour swatch, Show on matrix.
            // The two captions are drawn a touch larger than the body text.
            auto compLabel = []( const char* text ) {
                ImGui::SetWindowFontScale( 1.12f );
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted( text );
                ImGui::SetWindowFontScale( 1.0f );
                ImGui::SameLine();
            };
            compLabel( "Series:" );
            (void)componentToggleRow( "##tc_full", tp.ts_mask, kTsMaskAll );
            ImGui::SameLine();
            compLabel( "FFT:" );
            {
                const unsigned allowed = tp.is_complex
                    ? (unsigned)( CompAbs | CompAbs2 | CompRe | CompIm | CompArg | CompZ )
                    : kTsMaskAll;
                (void)componentToggleRow( "##fft_full", tp.fft_mask, allowed );
            }
            ImGui::SameLine();
            // Compact swatch (no RGBA fields): the header's single coloured picker,
            // moved down here while expanded.
            {
                float cw[4] = { tp.color.x, tp.color.y, tp.color.z, tp.color.w };
                if ( ImGui::ColorEdit4( "##tpcfull", cw,
                        ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel |
                        ImGuiColorEditFlags_NoTooltip ) )
                    tp.color = ImVec4( cw[0], cw[1], cw[2], cw[3] );
            }
            ImGui::SameLine();
            if ( ghostButton( ICON_LOCATION_DOT "  Show on matrix##tev_show" ) ) {
                for ( auto& pan : ctx.panels.panels ) {
                    if ( pan.selected == tp.matrix_idx && pan.image.width > 0 && pan.image.height > 0 ) {
                        pan.view_mode = MatrixPanel::ViewMode::Image2D;
                        const float u = ( tp.col + 0.5f ) / (float)pan.image.width;
                        const float v = rowToScreenV( tp.row, pan.image.height ); // y-up image
                        const float uv_sz = std::min( 1.0f / pan.zoom_scale, 1.0f );
                        pan.pan_u = std::clamp( u - uv_sz * 0.5f, 0.0f, 1.0f - uv_sz );
                        pan.pan_v = std::clamp( v - uv_sz * 0.5f, 0.0f, 1.0f - uv_sz );
                        break;
                    }
                }
            }
            attachTooltip( "Focus the Matrix View panel showing this point and centre on the pixel" );
            if ( !tp.times.empty() )
                ImGui::TextDisabled( "%d samples, t = %.1f \xe2\x80\xa6 %.1f ps",
                                     (int)tp.times.size(), (double)tp.times.front(), (double)tp.times.back() );
            ImGui::Unindent( 22.f );
        }

        if ( tp.flash_frames > 0 ) --tp.flash_frames;
        ImGui::PopID();
    }
    if ( to_delete >= 0 )
        points.erase( points.begin() + to_delete );

    // Consumed by the focus request above.
    ctx.tracked_points.focus_point_request = -1;

    ImGui::PopStyleVar();
    ImGui::EndChild();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
