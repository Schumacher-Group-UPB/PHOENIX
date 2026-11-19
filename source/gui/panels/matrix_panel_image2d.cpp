/**
 * @file matrix_panel_image2d.cpp
 * @brief The 2D matrix panel: texture quad, zoom/pan, tracking pickers and overlays.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <optional>
#include <utility>
#include <vector>
#include "implot.h"
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/panels/matrix_cut_sample.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/image_overlays.hpp"
#include "gui/widgets/mini_plot.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/widgets/zoom_pan.hpp"
#include "gui/windows/tracked_cuts.hpp"
#include "gui/windows/tracked_points.hpp"
#include "gui/windows/tracked_topology.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Maps the dragged screen rectangle to grid indices and commits it as the history region.
 * The rectangle is clamped to the grid, fft_shift undone, and the end indices stored exclusive,
 * with the solver paused while the live parameters are written.
 * @param[in,out] ctx [GuiContext&] GUI context; its solver is paused while the region is written.
 * @param[in,out] p [MatrixPanel&] Panel whose region drag, zoom, pan and fft_shift are read; the pick mode is cleared.
 * @param[in] img_cursor [ImVec2] Screen position of the image's top-left corner.
 * @param[in] img_size [ImVec2] Screen size of the drawn image in pixels.
 * @note Committing a region does not start history output; the user enables it in the Parameters window.
 */
void commitHistoryRegion( GuiContext& ctx, MatrixPanel& p, ImVec2 img_cursor, ImVec2 img_size ) {
    auto& sys = ctx.system();
    if ( p.image.width <= 0 || p.image.height <= 0 ) return;

    const float uv_size = 1.0f / p.zoom_scale;
    const auto rawIdx = [&]( ImVec2 pt, int w, int h ) {
        const float frac_c = ( pt.x - img_cursor.x ) / img_size.x;
        const float frac_r = ( pt.y - img_cursor.y ) / img_size.y;
        const float u      = std::clamp( p.pan_u + frac_c * uv_size, 0.f, 1.f );
        const int   ci     = std::max( 0, std::min( w - 1, (int)( u * w ) ) );
        const int   ri     = screenVToRow( p.pan_v + frac_r * uv_size, h );
        const int   sc     = fftShiftCoord( ci, w, p.fft_shift );
        const int   sr     = fftShiftCoord( ri, h, p.fft_shift );
        return std::pair<int, int>{ sc, sr };
    };

    const auto [c0, r0] = rawIdx( p.region_anchor, p.image.width, p.image.height );
    const auto [c1, r1] = rawIdx( p.region_current, p.image.width, p.image.height );
    const int x0 = std::min( c0, c1 ), x1 = std::max( c0, c1 );
    const int y0 = std::min( r0, r1 ), y1 = std::max( r0, r1 );

    ScopedSolverPause pause( ctx.solver_ctl );
    sys.history_matrix_start_x = (Type::uint32)x0;
    sys.history_matrix_end_x   = (Type::uint32)( x1 + 1 );
    sys.history_matrix_start_y = (Type::uint32)y0;
    sys.history_matrix_end_y   = (Type::uint32)( y1 + 1 );
    ctx.solver_ctl.markParametersDirty();

    p.history_region_pick = false;
    p.show_history_region = true;
}

/**
 * @brief Floating inset preview of the line cut the Line tool would commit.
 * A nested ImPlot reusing the minimap's cursor save/restore, placed in the corner away from
 * the highlighted line so the pick target is never covered. Component colours come from
 * standardComponents(), whose table order is 0 = |z|, 2 = Re, 3 = Im, 4 = arg.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the sampled line.
 * @param[in] p [const MatrixPanel&] Panel the line is sampled from.
 * @param[in] img_cursor [ImVec2] Screen position of the image's top-left corner.
 * @param[in] img_p1 [ImVec2] Screen position of the image's bottom-right corner.
 * @param[in] img_size [ImVec2] Screen size of the drawn image in pixels.
 * @param[in] axis [int] Line orientation; 0 places the inset beside a vertical line, otherwise above or below a horizontal one.
 * @param[in] index [int] Grid index of the line along the other axis.
 * @param[in] line_pos [float] Screen coordinate of the highlighted line along the axis perpendicular to it.
 */
void drawLinePreviewInset( GuiContext& ctx, const MatrixPanel& p,
                           ImVec2 img_cursor, ImVec2 img_p1, ImVec2 img_size,
                           int axis, int index, float line_pos ) {
    CutSamples cs;
    if ( !sampleCutInto( ctx, p, axis, index, cs ) ) return;
    const int n = (int)cs.abs_v.size();
    if ( n < 2 ) return;

    const float margin = 8.f;
    float iw = std::min( 240.f, std::max( 120.f, img_size.x * 0.42f ) );
    float ih = std::min( 140.f, std::max( 90.f,  img_size.y * 0.30f ) );
    iw = std::min( iw, img_size.x - 2.f * margin );
    ih = std::min( ih, img_size.y - 2.f * margin );
    if ( iw < 40.f || ih < 40.f ) return;

    ImVec2 p0;
    if ( axis == 0 ) {
        const bool line_right = line_pos > ( img_cursor.x + img_size.x * 0.5f );
        p0.x = line_right ? ( img_cursor.x + margin ) : ( img_p1.x - iw - margin );
        p0.y = img_cursor.y + margin;
    } else {
        const bool line_low = line_pos > ( img_cursor.y + img_size.y * 0.5f );
        p0.x = img_cursor.x + margin;
        p0.y = line_low ? ( img_cursor.y + margin ) : ( img_p1.y - ih - margin );
    }
    p0.x = std::clamp( p0.x, img_cursor.x + margin, img_p1.x - iw - margin );
    p0.y = std::clamp( p0.y, img_cursor.y + margin, img_p1.y - ih - margin );
    const ImVec2 p1( p0.x + iw, p0.y + ih );

    const double coord_min = -0.5 * cs.L_along;
    const double xscale    = cs.L_along / (double)n;
    const double xstart    = coord_min + 0.5 * xscale;
    const auto comps = standardComponents();

    const ImVec2 cursor_before = ImGui::GetCursorPos();
    ImGui::SetCursorScreenPos( p0 );
    ImGui::PushID( "cutprev" );
    if ( ImPlot::BeginPlot( "##cutprev", ImVec2( iw, ih ), ImPlotFlags_CanvasOnly ) ) {
        ImPlot::SetupAxes( nullptr, nullptr, ImPlotAxisFlags_NoTickLabels, ImPlotAxisFlags_NoTickLabels );
        if ( !cs.is_complex || p.show_abs_curve ) {
            ImPlotSpec s; s.LineColor = comps[0].col;
            ImPlot::PlotLine( "|z|", cs.abs_v.data(), n, (float)xscale, (float)xstart, s );
        }
        if ( cs.is_complex && p.show_re_curve ) {
            ImPlotSpec s; s.LineColor = comps[2].col;
            ImPlot::PlotLine( "Re", cs.re_v.data(), n, (float)xscale, (float)xstart, s );
        }
        if ( cs.is_complex && p.show_im_curve ) {
            ImPlotSpec s; s.LineColor = comps[3].col;
            ImPlot::PlotLine( "Im", cs.im_v.data(), n, (float)xscale, (float)xstart, s );
        }
        if ( cs.is_complex && p.show_arg_curve ) {
            ImPlotSpec s; s.LineColor = comps[4].col;
            ImPlot::PlotLine( "arg", cs.arg_v.data(), n, (float)xscale, (float)xstart, s );
        }
        ImPlot::EndPlot();
    }
    ImGui::PopID();
    ImGui::SetCursorPos( cursor_before );

    ImGui::GetWindowDrawList()->AddRect( p0, p1, IM_COL32( 90, 210, 255, 220 ), 0.f, 0, 1.5f );
}
}

void renderMatrixPanelImage2D( GuiContext& ctx, MatrixPanel& p, ImVec2 avail ) {
    auto& sys = ctx.system();

    if ( avail.x < 1.f ) return;

    const float full_w = avail.x;
    const float full_h = std::max( 10.f, avail.y );
    const float axis_margin_l = p.show_axis_ticks ? 46.f : 0.f;
    const float axis_margin_b = p.show_axis_ticks ? 22.f : 0.f;
    const auto layout = computeLetterboxLayoutInset( ImVec2( full_w, full_h ), p.image.width, p.image.height,
                                                     p.square_aspect, axis_margin_l, axis_margin_b );
    ImVec2 img_size = layout.img_size;
    const float off_x = layout.cursor_offset.x, off_y = layout.cursor_offset.y;

    if ( !p.image.tex ) return;

    const float  uv_size = 1.0f / p.zoom_scale;
    const ImVec2 uv0( p.pan_u,            1.0f - p.pan_v            );
    const ImVec2 uv1( p.pan_u + uv_size,  1.0f - p.pan_v - uv_size );

    const ImTextureID tex_id = p.image.imguiTextureId();

    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 pre_cursor = ImGui::GetCursorScreenPos();

    if ( p.square_aspect )
        dl->AddRectFilled( pre_cursor,
                           ImVec2( pre_cursor.x + full_w, pre_cursor.y + full_h ),
                           ImGui::GetColorU32( ImGuiCol_WindowBg ) );

    ImVec2 img_cursor( pre_cursor.x + off_x, pre_cursor.y + off_y );
    ImVec2 img_p1( img_cursor.x + img_size.x, img_cursor.y + img_size.y );

    ImGui::InvisibleButton( "##canvas", ImVec2( full_w, full_h ) );
    const bool is_hovered = ImGui::IsItemHovered();
    const bool is_active  = ImGui::IsItemActive();

    dl->AddImage( tex_id, img_cursor, img_p1, uv0, uv1 );

    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const bool in_image = mouse.x >= img_cursor.x && mouse.x <= img_p1.x
                        && mouse.y >= img_cursor.y && mouse.y <= img_p1.y;

    const float prev_zoom = p.zoom_scale, prev_u = p.pan_u, prev_v = p.pan_v;
    applyZoomPanInteraction( p.zoom_scale, p.pan_u, p.pan_v,
                             img_cursor, img_size,
                             is_hovered, is_active, in_image,
                             !( p.history_region_pick || p.topology_tool
                                              || p.line_tool || p.point_tool ) );

    if ( p.linked_zoom &&
         ( p.zoom_scale != prev_zoom || p.pan_u != prev_u || p.pan_v != prev_v ) ) {
        for ( auto& other : ctx.panels.panels ) {
            if ( &other == &p || !other.linked_zoom ) continue;
            other.zoom_scale = p.zoom_scale;
            other.pan_u      = p.pan_u;
            other.pan_v      = p.pan_v;
        }
    }

    if ( !p.is_result && p.history_region_pick && in_image ) {
        if ( ImGui::IsMouseClicked( ImGuiMouseButton_Left ) ) {
            p.region_anchor   = mouse;
            p.region_current  = mouse;
            p.region_dragging = true;
        } else if ( p.region_dragging && is_active ) {
            p.region_current = mouse;
        }
        if ( p.region_dragging && ImGui::IsMouseReleased( ImGuiMouseButton_Left ) ) {
            p.region_dragging = false;
            commitHistoryRegion( ctx, p, img_cursor, img_size );
        }
        if ( p.region_dragging ) {
            const ImVec2 r0( std::min( p.region_anchor.x, p.region_current.x ),
                             std::min( p.region_anchor.y, p.region_current.y ) );
            const ImVec2 r1( std::max( p.region_anchor.x, p.region_current.x ),
                             std::max( p.region_anchor.y, p.region_current.y ) );
            dl->AddRectFilled( r0, r1, IM_COL32( 255, 200, 80, 40 ) );
            dl->AddRect( r0, r1, IM_COL32( 255, 200, 80, 230 ), 0.f, 0, 1.5f );
        }
    }

    const bool tools_free = !p.is_result && ctx.matrices.validIndex( p.selected )
                          && p.image.width > 0 && p.image.height > 0;
    const bool fft_ok = !p.fft_shift;

    const auto scrToCell = [&]( const ImVec2& pt, int& oc, int& orow ) {
        const float uv2 = 1.0f / p.zoom_scale;
        const float fc  = ( pt.x - img_cursor.x ) / img_size.x;
        const float fr  = ( pt.y - img_cursor.y ) / img_size.y;
        const int   ci  = std::clamp( (int)( ( p.pan_u + fc * uv2 ) * p.image.width ), 0, p.image.width - 1 );
        const int   ri  = screenVToRow( p.pan_v + fr * uv2, p.image.height );
        oc   = fftShiftCoord( ci, p.image.width, p.fft_shift );
        orow = fftShiftCoord( ri, p.image.height, p.fft_shift );
    };
    const auto cellToScreen = [&]( int src_c, int src_r, float& sx, float& sy ) {
        const int   dc  = fftShiftCoord( src_c, p.image.width, p.fft_shift );
        const int   dr  = fftShiftCoord( src_r, p.image.height, p.fft_shift );
        const float uv2 = 1.0f / p.zoom_scale;
        sx = img_cursor.x + ( ( ( dc + 0.5f ) / (float)p.image.width - p.pan_u ) / uv2 ) * img_size.x;
        sy = img_cursor.y + ( ( rowToScreenV( dr, p.image.height ) - p.pan_v ) / uv2 ) * img_size.y;
    };
    const auto cellToPhys = [&]( int c, int r ) {
        return std::pair<double, double>{ ( c + 0.5 ) * (double)sys.p.dx - 0.5 * (double)sys.p.L_x,
                                          ( r + 0.5 ) * (double)sys.p.dy - 0.5 * (double)sys.p.L_y };
    };

    if ( tools_free && p.point_tool && in_image ) {
        int c = 0, r = 0; scrToCell( mouse, c, r );
        float sx = 0.f, sy = 0.f; cellToScreen( c, r, sx, sy );
        const ImU32 col = IM_COL32( 255, 210, 90, 235 );
        dl->AddLine( ImVec2( sx - 8.f, sy ), ImVec2( sx + 8.f, sy ), col, 1.5f );
        dl->AddLine( ImVec2( sx, sy - 8.f ), ImVec2( sx, sy + 8.f ), col, 1.5f );
        dl->AddCircle( ImVec2( sx, sy ), 5.f, col, 0, 1.5f );

        double val = 0.0;
        bool   ok  = false;
        std::unique_lock<std::mutex> lock;
        if ( ctx.matrices.validIndex( p.selected ) && ctx.solver_ctl.lockDisplay( lock ) ) {
            const auto& desc = ctx.matrices[p.selected];
            const std::size_t idx = (std::size_t)r * (std::size_t)p.image.width + (std::size_t)c;
            const DisplayView v = desc.displayView();
            if ( idx < v.size ) {
                val = v.cdata ? complexComponent( v.cdata[idx], p.display_mode ) : (double)v.rdata[idx];
                ok  = true;
            }
        }
        const double x_phys = ( c + 0.5 ) * (double)sys.p.dx - 0.5 * (double)sys.p.L_x;
        const double y_phys = ( r + 0.5 ) * (double)sys.p.dy - 0.5 * (double)sys.p.L_y;
        char buf[192];
        if ( ok )
            std::snprintf( buf, sizeof( buf ), "(%d, %d)\nx=%.3f  y=%.3f\nval=%.4e", c, r, x_phys, y_phys, val );
        else
            std::snprintf( buf, sizeof( buf ), "(%d, %d)\nx=%.3f  y=%.3f\nval=n/a", c, r, x_phys, y_phys );
        const ImVec2 tsz = ImGui::CalcTextSize( buf );
        ImVec2       box_p( sx + 14.f, sy + 12.f );
        box_p.x = std::clamp( box_p.x, img_cursor.x + 4.f, img_p1.x - tsz.x - 6.f );
        box_p.y = std::clamp( box_p.y, img_cursor.y + 4.f, img_p1.y - tsz.y - 6.f );
        dl->AddRectFilled( ImVec2( box_p.x - 5.f, box_p.y - 4.f ),
                           ImVec2( box_p.x + tsz.x + 5.f, box_p.y + tsz.y + 4.f ), IM_COL32( 0, 0, 0, 195 ) );
        dl->AddRect( ImVec2( box_p.x - 5.f, box_p.y - 4.f ),
                     ImVec2( box_p.x + tsz.x + 5.f, box_p.y + tsz.y + 4.f ), col, 0.f, 0, 1.f );
        dl->AddText( box_p, IM_COL32( 255, 255, 255, 235 ), buf );

        if ( ImGui::IsMouseClicked( ImGuiMouseButton_Left ) ) {
            TrackedPoint tp;
            tp.matrix_idx = p.selected;
            tp.col = c; tp.row = r;
            tp.x_phys = (float)x_phys;
            tp.y_phys = (float)y_phys;
            char lbuf[128];
            std::snprintf( lbuf, sizeof( lbuf ), "%s @ (%d,%d)  t\xe2\x82\x80=%.1fps",
                           ctx.matrices[p.selected].label.c_str(), c, r, (double)sys.p.t );
            tp.label      = lbuf;
            tp.is_complex = ctx.matrices[p.selected].isComplex();
            ctx.tracked_points.add( std::move( tp ), &ctx );
            ctx.windows.tracked_points.open = true;
            p.point_tool = false;
        }
    }

    if ( tools_free && p.line_tool && in_image ) {
        int c = 0, r = 0; scrToCell( mouse, c, r );
        const ImU32 col = IM_COL32( 90, 210, 255, 235 );
        if ( p.line_axis == 0 ) {
            float sx = 0.f, sy = 0.f; cellToScreen( c, 0, sx, sy );
            dl->AddLine( ImVec2( sx, img_cursor.y ), ImVec2( sx, img_p1.y ), col, 1.5f );
            drawLinePreviewInset( ctx, p, img_cursor, img_p1, img_size, 0, c, sx );
        } else {
            float sx = 0.f, sy = 0.f; cellToScreen( 0, r, sx, sy );
            dl->AddLine( ImVec2( img_cursor.x, sy ), ImVec2( img_p1.x, sy ), col, 1.5f );
            drawLinePreviewInset( ctx, p, img_cursor, img_p1, img_size, 1, r, sy );
        }
        if ( ImGui::IsMouseClicked( ImGuiMouseButton_Left ) ) {
            const int idx = ( p.line_axis == 0 ) ? c : r;
            TrackedCut tc;
            tc.matrix_idx  = p.selected;
            tc.slice_axis  = p.line_axis;
            tc.slice_index = idx;
            tc.slice_len   = ( p.line_axis == 0 ) ? (int)sys.p.N_r : (int)sys.p.N_c;
            tc.is_complex  = ctx.matrices[p.selected].isComplex();
            char lbuf[160];
            std::snprintf( lbuf, sizeof( lbuf ), "%s | %c-cut @ %d  t\xe2\x82\x80=%.1fps",
                           ctx.matrices[p.selected].label.c_str(),
                           ( p.line_axis == 0 ) ? 'X' : 'Y', idx, (double)sys.p.t );
            tc.label = lbuf;
            ctx.tracked_cuts.add( std::move( tc ), &ctx );
            ctx.windows.tracked_cuts.open = true;
            p.line_tool = false;
        }
    }

    if ( tools_free && p.topology_tool && fft_ok ) {
        if ( in_image && ImGui::IsMouseClicked( ImGuiMouseButton_Left ) ) {
            p.topology_anchor   = mouse;
            p.topology_current  = mouse;
            p.topology_dragging = true;
        } else if ( p.topology_dragging && is_active ) {
            p.topology_current = mouse;
        }
        if ( p.topology_dragging && ImGui::IsMouseReleased( ImGuiMouseButton_Left ) ) {
            p.topology_dragging = false;
            const float drag_px = std::hypot( p.topology_current.x - p.topology_anchor.x,
                                              p.topology_current.y - p.topology_anchor.y );
            if ( drag_px >= 6.f ) {
                int ca = 0, ra = 0, cb = 0, rb = 0;
                scrToCell( p.topology_anchor, ca, ra );
                scrToCell( p.topology_current, cb, rb );
                const auto [ax, ay] = cellToPhys( ca, ra );
                const auto [bx, by] = cellToPhys( cb, rb );
                const double radius = std::hypot( bx - ax, by - ay );
                const std::string label = "circle" + std::to_string( (int)ctx.tracked_topologies.tracks.size() + 1 );
                ctx.tracked_topologies.create( ctx, p.selected, ctx.matrices[p.selected].name, label, ax, ay, radius );
            } else {
                const std::string label = "whole" + std::to_string( (int)ctx.tracked_topologies.tracks.size() + 1 );
                ctx.tracked_topologies.create( ctx, p.selected, ctx.matrices[p.selected].name, label, 0.0, 0.0, 0.0 );
            }
            p.topology_tool = false;
        }
        if ( p.topology_dragging ) {
            const float rr = std::hypot( p.topology_current.x - p.topology_anchor.x,
                                         p.topology_current.y - p.topology_anchor.y );
            dl->AddCircle( p.topology_anchor, rr, IM_COL32( 120, 255, 160, 235 ), 0, 1.5f );
            dl->AddCircleFilled( p.topology_anchor, 3.f, IM_COL32( 120, 255, 160, 235 ) );
        }
    }

    if ( !p.is_result && ( p.show_history_region || p.history_region_pick ) ) {
        const int w = p.image.width, h = p.image.height;
        if ( w > 0 && h > 0 ) {
            const float reg_uv = 1.0f / p.zoom_scale;
            const auto toScreen = [&]( int c, int r ) {
                const float u = ( c + 0.5f ) / (float)w;
                const float v = rowToScreenV( r, h );
                return ImVec2( img_cursor.x + ( ( u - p.pan_u ) / reg_uv ) * img_size.x,
                               img_cursor.y + ( ( v - p.pan_v ) / reg_uv ) * img_size.y );
            };
            const auto toDisplay = [&]( int raw_c, int raw_r ) {
                return std::pair<int, int>{ fftShiftCoord( raw_c, w, p.fft_shift ),
                                            fftShiftCoord( raw_r, h, p.fft_shift ) };
            };
            const auto [c0, r0] = toDisplay( (int)sys.history_matrix_start_x, (int)sys.history_matrix_start_y );
            const auto [c1, r1] = toDisplay( std::max( 0, (int)sys.history_matrix_end_x - 1 ),
                                             std::max( 0, (int)sys.history_matrix_end_y - 1 ) );
            ImVec2 s0 = toScreen( c0, r0 );
            ImVec2 s1 = toScreen( c1, r1 );
            s0.x = std::clamp( s0.x, img_cursor.x, img_p1.x );
            s0.y = std::clamp( s0.y, img_cursor.y, img_p1.y );
            s1.x = std::clamp( s1.x, img_cursor.x, img_p1.x );
            s1.y = std::clamp( s1.y, img_cursor.y, img_p1.y );
            dl->AddRect( s0, s1, IM_COL32( 255, 200, 80, 255 ), 0.f, 0, 1.5f );
        }
    }

    if ( is_hovered && in_image )
        ImGui::SetMouseCursor( p.zoom_scale > 1.001f
                               ? ImGuiMouseCursor_ResizeAll
                               : ImGuiMouseCursor_Arrow );

    if ( is_hovered && p.is_result && p.result_N_c > 0 && p.result_N_r > 0
         && p.image.width == p.result_N_c && p.image.height == p.result_N_r ) {
        const ImVec2 mpos   = ImGui::GetMousePos();
        const float  frac_c = ( mpos.x - img_cursor.x ) / img_size.x;
        const float  frac_r = ( mpos.y - img_cursor.y ) / img_size.y;
        const float  cur_uv = 1.0f / p.zoom_scale;
        const int    ci     = std::max( 0, std::min( p.image.width - 1,
                                                     (int)( ( p.pan_u + frac_c * cur_uv ) * p.image.width ) ) );
        const int    ri     = screenVToRow( p.pan_v + frac_r * cur_uv, p.image.height );
        const std::size_t idx_px = (std::size_t)fftShiftIndex( ri, ci, p.image.width, p.image.height, p.fft_shift );

        double val = 0.0;
        bool   ok  = false;
        if ( p.result_is_complex ) {
            if ( idx_px < p.result_complex.size() ) {
                val = complexComponent( p.result_complex[idx_px], p.display_mode );
                ok  = true;
            }
        } else if ( idx_px < p.result_real.size() ) {
            val = (double)p.result_real[idx_px];
            ok  = true;
        }

        if ( ok ) {
            const double x_phys = ( ci + 0.5 ) / (double)p.result_N_c * (double)p.result_L_x - 0.5 * (double)p.result_L_x;
            const double y_phys = ( ri + 0.5 ) / (double)p.result_N_r * (double)p.result_L_y - 0.5 * (double)p.result_L_y;
            ImGui::SetTooltip( "x = %.3f\ny = %.3f\nval = %.4e", x_phys, y_phys, val );
        }
    } else if ( is_hovered && ctx.matrices.validIndex( p.selected )
                && !( p.point_tool || p.line_tool || p.topology_tool ) ) {
        const auto& desc       = ctx.matrices[p.selected];
        const bool  is_complex = desc.isComplex();

        const ImVec2 mpos   = ImGui::GetMousePos();
        const float  frac_c = ( mpos.x - img_cursor.x ) / img_size.x;
        const float  frac_r = ( mpos.y - img_cursor.y ) / img_size.y;
        const float  cur_uv = 1.0f / p.zoom_scale;
        const float  tex_u  = p.pan_u + frac_c * cur_uv;
        const int    ci     = std::max( 0, std::min( p.image.width - 1, (int)( tex_u * p.image.width ) ) );
        const int    ri     = screenVToRow( p.pan_v + frac_r * cur_uv, p.image.height );

        double val = 0.0;
        {
            std::unique_lock<std::mutex> lock;
            if ( ctx.solver_ctl.lockDisplay( lock ) ) {
                if ( is_complex && desc.complex_mat ) {
                    const auto& hd = desc.complex_mat->getDisplayData();
                    if ( !hd.empty() ) {
                        const int idx_px = fftShiftIndex( ri, ci, p.image.width, p.image.height, p.fft_shift );
                        val = complexComponent( hd[idx_px], p.display_mode );
                    }
                } else if ( desc.real_mat ) {
                    const auto& hd = desc.real_mat->getDisplayData();
                    if ( !hd.empty() ) {
                        const int idx_px = fftShiftIndex( ri, ci, p.image.width, p.image.height, p.fft_shift );
                        val = (double)hd[idx_px];
                    }
                }
            }
        }

        const double x_phys = ( ci + 0.5 ) * (double)sys.p.dx - 0.5 * (double)sys.p.L_x;
        const double y_phys = ( ri + 0.5 ) * (double)sys.p.dy - 0.5 * (double)sys.p.L_y;

        ImGui::SetTooltip( "x = %.3f\ny = %.3f\nval = %.4e\nRight click to track", x_phys, y_phys, val );
    }

    auto& tracked = ctx.tracked_points.points;
    const auto pointScreen = [&]( const TrackedPoint& tp ) -> std::optional<ImVec2> {
        if ( !tp.enabled || tp.matrix_idx != p.selected ) return std::nullopt;
        const int dc = fftShiftCoord( tp.col, p.image.width, p.fft_shift );
        const int dr = fftShiftCoord( tp.row, p.image.height, p.fft_shift );
        const float u  = ( dc + 0.5f ) / (float)p.image.width;
        const float v  = rowToScreenV( dr, p.image.height );
        const float frac_c = ( u - p.pan_u ) / uv_size;
        const float frac_r = ( v - p.pan_v ) / uv_size;
        const float sx = img_cursor.x + frac_c * img_size.x;
        const float sy = img_cursor.y + frac_r * img_size.y;
        if ( sx < img_cursor.x || sx > img_p1.x || sy < img_cursor.y || sy > img_p1.y )
            return std::nullopt;
        return ImVec2( sx, sy );
    };

    int  hovered_pt = -1;
    if ( is_hovered && in_image ) {
        const float r    = 7.f * ( ImGui::GetFontSize() / 13.f );
        const float r2   = r * r;
        const ImVec2 mouse = ImGui::GetIO().MousePos;
        for ( int tp_idx = 0; tp_idx < (int)tracked.size(); ++tp_idx ) {
            const auto pos = pointScreen( tracked[tp_idx] );
            if ( !pos ) continue;
            const float dx  = mouse.x - pos->x;
            const float dy  = mouse.y - pos->y;
            const float d2  = dx * dx + dy * dy;
            if ( d2 < r2 ) { hovered_pt = tp_idx; }
        }
    }

    if ( is_hovered && in_image && hovered_pt < 0 && ctx.matrices.validIndex( p.selected )
         && ImGui::IsMouseClicked( ImGuiMouseButton_Right ) ) {
        const ImVec2 rmouse  = ImGui::GetMousePos();
        const float  rfrac_c = ( rmouse.x - img_cursor.x ) / img_size.x;
        const float  rfrac_r = ( rmouse.y - img_cursor.y ) / img_size.y;
        const float  rcur_uv = 1.0f / p.zoom_scale;
        const float  rtex_u  = p.pan_u + rfrac_c * rcur_uv;
        const int    rci = std::max( 0, std::min( p.image.width - 1, (int)( rtex_u * p.image.width ) ) );
        const int    rri = screenVToRow( p.pan_v + rfrac_r * rcur_uv, p.image.height );
        const int    src_ri = fftShiftCoord( rri, p.image.height, p.fft_shift );
        const int    src_ci = fftShiftCoord( rci, p.image.width, p.fft_shift );

        const double rx_phys = ( src_ci + 0.5 ) * (double)sys.p.dx - 0.5 * (double)sys.p.L_x;
        const double ry_phys = ( src_ri + 0.5 ) * (double)sys.p.dy - 0.5 * (double)sys.p.L_y;

        TrackedPoint tp;
        tp.matrix_idx = p.selected;
        tp.col        = src_ci;
        tp.row        = src_ri;
        tp.x_phys     = (float)rx_phys;
        tp.y_phys     = (float)ry_phys;
        {
            const std::string& mat_name = ctx.matrices[p.selected].label;
            char lbuf[128];
            snprintf( lbuf, sizeof( lbuf ),
                      "%s @ (%d,%d)  t\xe2\x82\x80=%.1fps",
                      mat_name.c_str(), src_ci, src_ri, (double)sys.p.t );
            tp.label = lbuf;
        }
        tp.is_complex = ctx.matrices[p.selected].isComplex();
        ctx.tracked_points.add( std::move( tp ), &ctx );
        ctx.windows.tracked_points.open = true;
    }

    if ( !p.hist_max.empty() ) {
        const std::vector<float> maxv = lastN( p.hist_max, (size_t)p.hist_window );

        const float mw     = 180.f;
        const float mh     = 46.f;
        const float margin = 8.f;
        const ImVec2 mp0( img_p1.x - mw - margin, img_cursor.y + margin );
        const ImVec2 mp1( img_p1.x - margin, mp0.y + mh );

        dl->AddRect( mp0, mp1, IM_COL32( 180, 180, 180, 100 ) );
        char htxt[64];
        snprintf( htxt, sizeof( htxt ), "max=%.3e", maxv.back() );
        drawMiniHistPlot( dl, mp0, mp1, maxv.data(), (int)maxv.size(),
                          IM_COL32( 80, 220, 170, 220 ), htxt );
    }

    if ( p.zoom_scale > 1.01f ) {
        const auto mini = drawMinimap( dl, tex_id, img_cursor, img_p1, img_size,
                                       p.zoom_scale, p.pan_u, p.pan_v );

        for ( int tp_idx = 0; tp_idx < (int)tracked.size(); ++tp_idx ) {
            const auto& mtp = tracked[tp_idx];
            if ( !mtp.enabled || mtp.matrix_idx != p.selected ) continue;
            const int   mdc = fftShiftCoord( mtp.col, p.image.width, p.fft_shift );
            const int   mdr = fftShiftCoord( mtp.row, p.image.height, p.fft_shift );
            const float mu  = ( mdc + 0.5f ) / (float)p.image.width;
            const float mv  = rowToScreenV( mdr, p.image.height );
            const float mx  = mini.p0.x + mu * mini.dim;
            const float my  = mini.p0.y + mv * mini.dim;
            if ( mx < mini.p0.x || mx > mini.p1.x || my < mini.p0.y || my > mini.p1.y ) continue;
            float mr, mg, mb;
            ImGui::ColorConvertHSVtoRGB( (float)( tp_idx % 8 ) / 8.0f, 0.85f, 1.0f, mr, mg, mb );
            dl->AddCircleFilled( ImVec2( mx, my ), 2.5f,
                                 IM_COL32( (int)( mr * 255 ), (int)( mg * 255 ), (int)( mb * 255 ), 220 ) );
        }
    }

    {
        const bool highlight = ctx.windows.tracked_points.ts_hovered;
        int  menu_pt = -1; ///< tracked point this frame's popup was opened for
        for ( int tp_idx = 0; tp_idx < (int)tracked.size(); ++tp_idx ) {
            const auto& tp = tracked[tp_idx];
            const auto pos = pointScreen( tp );
            if ( !pos ) continue;
            const ImVec2 sx( pos->x, pos->y );
            const bool is_hovered_pt = ( tp_idx == hovered_pt );

            float mr, mg, mb;
            ImGui::ColorConvertHSVtoRGB( (float)( tp_idx % 8 ) / 8.0f, 0.85f, 1.0f, mr, mg, mb );
            const int   alpha = ( highlight || is_hovered_pt ) ? 230 : 180;
            const ImU32 col   = IM_COL32( (int)( mr * 255 ), (int)( mg * 255 ), (int)( mb * 255 ), alpha );
            const float arm   = ( highlight || is_hovered_pt ) ? 10.f : 7.f;
            const float rad   = ( highlight || is_hovered_pt ) ? 7.f : 5.f;
            const float lw    = ( highlight || is_hovered_pt ) ? 2.0f : 1.5f;

            dl->AddLine( ImVec2( sx.x - arm, sx.y ), ImVec2( sx.x + arm, sx.y ), col, lw );
            dl->AddLine( ImVec2( sx.x, sx.y - arm ), ImVec2( sx.x, sx.y + arm ), col, lw );
            dl->AddCircle( sx, rad, col, 0, lw );

            if ( is_hovered_pt ) {
                const auto& pc = tp.color;
                dl->AddCircleFilled( sx, 3.f,
                                     IM_COL32( (int)( pc.x * 255 ), (int)( pc.y * 255 ),
                                               (int)( pc.z * 255 ), 230 ) );
            }

            if ( highlight ) {
                const ImVec2 tpos( sx.x + rad + 3.f, sx.y - 7.f );
                const char*  lbl = tp.label.c_str();
                const ImVec2 tsz = ImGui::CalcTextSize( lbl );
                dl->AddRectFilled( ImVec2( tpos.x - 2.f, tpos.y - 1.f ),
                                   ImVec2( tpos.x + tsz.x + 2.f, tpos.y + tsz.y + 1.f ),
                                   IM_COL32( 0, 0, 0, 160 ) );
                dl->AddText( tpos, col, lbl );
            }
        }

        ImGui::PushID( p.panel_id );
        if ( hovered_pt >= 0 && ctx.matrices.validIndex( p.selected ) ) {
            const auto& tp = tracked[hovered_pt];
            const double px = ( tp.col + 0.5 ) * (double)sys.p.dx - 0.5 * (double)sys.p.L_x;
            const double py = ( tp.row + 0.5 ) * (double)sys.p.dy - 0.5 * (double)sys.p.L_y;
            double val = 0.0;
            if ( tp.is_complex ) {
                const Type::complex z( tp.values_re.empty() ? 0.f : tp.values_re.back(),
                                       tp.values_im.empty() ? 0.f : tp.values_im.back() );
                val = complexComponent( z, p.display_mode );
            } else if ( !tp.values_abs.empty() ) {
                val = tp.values_abs.back();
            }
            if ( p.log_scale && !isPhase( p.display_mode ) )
                val = std::log10( std::max( val, 1e-30 ) );

            ImGui::BeginTooltip();
            ImGui::TextUnformatted( tp.label.c_str() );
            ImGui::Text( "grid (%d, %d)   x = %.3f \xc2\xb5m, y = %.3f \xc2\xb5m",
                         tp.col, tp.row, px, py );
            ImGui::Text( "value = %.4e   samples = %d", val, (int)tp.times.size() );
            ImGui::EndTooltip();

            if ( ImGui::IsMouseReleased( ImGuiMouseButton_Right ) ) {
                menu_pt = hovered_pt;
                ImGui::OpenPopup( "##pt_menu" );
            }
        }
        int remove_idx = -1;
        if ( ImGui::BeginPopup( "##pt_menu" ) ) {
            if ( menu_pt >= 0 && menu_pt < (int)tracked.size() ) {
                if ( ImGui::MenuItem( "Jump To" ) ) {
                    ctx.tracked_points.focus_point_request = menu_pt;
                    ctx.windows.tracked_points.open = true;
                    ImGui::SetWindowFocus( kTimeEvolutionWindowId );
                }
                if ( ImGui::MenuItem( "Remove" ) )
                    remove_idx = menu_pt;
                ImGui::Separator();
                ImGui::TextDisabled( "Colour" );
                ImGui::SameLine();
                float cw[4] = { tracked[menu_pt].color.x, tracked[menu_pt].color.y,
                                tracked[menu_pt].color.z, tracked[menu_pt].color.w };
                if ( ImGui::ColorEdit4( "##pt_col", cw,
                        ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel |
                        ImGuiColorEditFlags_NoTooltip ) )
                    tracked[menu_pt].color = ImVec4( cw[0], cw[1], cw[2], cw[3] );
            }
            ImGui::EndPopup();
            if ( remove_idx >= 0 )
                tracked.erase( tracked.begin() + remove_idx );
        }
        ImGui::PopID();
    }

    if ( ctx.tracked_topologies.show_overlay && !p.fft_shift && ctx.matrices.validIndex( p.selected ) ) {
        const std::string& matname = ctx.matrices[p.selected].name;
        const auto physToScreen = [&]( double px, double py, float& sx, float& sy ) {
            const float u  = (float)( ( px + 0.5 * (double)sys.p.L_x ) / (double)sys.p.L_x );
            const float rr = (float)( ( py + 0.5 * (double)sys.p.L_y ) / (double)sys.p.L_y );
            const float vv = 1.0f - rr;
            sx = img_cursor.x + ( ( u - p.pan_u ) / uv_size ) * img_size.x;
            sy = img_cursor.y + ( ( vv - p.pan_v ) / uv_size ) * img_size.y;
        };
        int whole_label_row = 0;
        for ( const auto& tt : ctx.tracked_topologies.tracks ) {
            if ( !tt.enabled || tt.matrix != matname ) continue;

            if ( tt.radius > 0.0 ) {
                float cx = 0.f, cy = 0.f, ex = 0.f, ey = 0.f;
                physToScreen( tt.center_x, tt.center_y, cx, cy );
                physToScreen( tt.center_x + tt.radius, tt.center_y, ex, ey );
                const float rr = std::fabs( ex - cx );
                dl->AddCircle( ImVec2( cx, cy ), rr, IM_COL32( 120, 255, 160, 200 ), 0, 1.5f );
                char lb[96];
                std::snprintf( lb, sizeof( lb ), "%s  Q=%+.0f  n=%d",
                               tt.label.c_str(), tt.latest_charge, tt.latest_count );
                const ImVec2 tsz = ImGui::CalcTextSize( lb );
                const ImVec2 tp( cx - tsz.x * 0.5f, cy - rr - tsz.y - 4.f );
                dl->AddRectFilled( ImVec2( tp.x - 2.f, tp.y - 1.f ),
                                   ImVec2( tp.x + tsz.x + 2.f, tp.y + tsz.y + 1.f ),
                                   IM_COL32( 0, 0, 0, 170 ) );
                dl->AddText( tp, IM_COL32( 120, 255, 160, 255 ), lb );
            } else {
                char lb[96];
                std::snprintf( lb, sizeof( lb ), "%s  Q=%+.0f  n=%d",
                               tt.label.c_str(), tt.latest_charge, tt.latest_count );
                const ImVec2 tsz = ImGui::CalcTextSize( lb );
                const ImVec2 tp( img_cursor.x + 6.f,
                                 img_cursor.y + 6.f + whole_label_row * ( tsz.y + 3.f ) );
                dl->AddRectFilled( ImVec2( tp.x - 3.f, tp.y - 2.f ),
                                   ImVec2( tp.x + tsz.x + 3.f, tp.y + tsz.y + 2.f ),
                                   IM_COL32( 0, 0, 0, 170 ) );
                dl->AddText( tp, IM_COL32( 120, 255, 160, 255 ), lb );
                ++whole_label_row;
            }

            for ( const auto& vt : tt.latest ) {
                float sx = 0.f, sy = 0.f;
                physToScreen( vt.x, vt.y, sx, sy );
                if ( sx < img_cursor.x || sx > img_p1.x || sy < img_cursor.y || sy > img_p1.y ) continue;

                const ImU32 col = ( vt.charge > 0 ) ? IM_COL32( 255, 80, 80, 230 )
                                                    : IM_COL32( 90, 150, 255, 230 );
                dl->AddCircleFilled( ImVec2( sx, sy ), 4.f, col );
                if ( vt.charge > 1 || vt.charge < -1 )
                    dl->AddCircle( ImVec2( sx, sy ), 8.f, col, 0, 1.5f );

                char cbuf[16];
                std::snprintf( cbuf, sizeof( cbuf ), "%+d", vt.charge );
                const ImVec2 tsz  = ImGui::CalcTextSize( cbuf );
                const ImVec2 tpos( sx - tsz.x * 0.5f, sy - 4.f - tsz.y - 3.f );
                dl->AddRectFilled( ImVec2( tpos.x - 2.f, tpos.y - 1.f ),
                                   ImVec2( tpos.x + tsz.x + 2.f, tpos.y + tsz.y + 1.f ),
                                   IM_COL32( 0, 0, 0, 180 ) );
                dl->AddText( tpos, col, cbuf );
            }
        }
    }

    if ( p.show_colorbar && ( !p.hist_min.empty() || ( p.is_result && p.result_range_valid ) ) ) {
        auto& cp = ctx.colormaps.resolve( p.colormap_idx, isPhase( p.display_mode ) );
        const bool   use_result_range = p.is_result && p.result_range_valid;
        const double auto_vmax = use_result_range ? p.result_vmax : (double)p.hist_max.back();
        const double auto_vmin = use_result_range ? p.result_vmin : (double)p.hist_min.back();
        const double cb_vmax = p.use_manual_range ? p.manual_max : auto_vmax;
        const double cb_vmin = p.use_manual_range ? p.manual_min : auto_vmin;
        drawColorbar( dl, cp, img_cursor, img_p1, img_size, cb_vmin, cb_vmax );
    }

    if ( p.show_axis_ticks && p.image.width > 0 && p.image.height > 0 ) {
        const float axis_L_x = p.is_result ? p.result_L_x : (float)sys.p.L_x;
        const float axis_L_y = p.is_result ? p.result_L_y : (float)sys.p.L_y;
        drawAxisTicksOutside( dl, img_cursor, img_p1, img_size,
                              p.zoom_scale, p.pan_u, p.pan_v,
                              axis_L_x, axis_L_y );
    }
}

}

#endif
