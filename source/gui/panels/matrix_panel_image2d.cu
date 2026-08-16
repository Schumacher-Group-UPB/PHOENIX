#ifdef SFML_RENDER

#include <algorithm>
#include <cstdio>
#include <utility>
#include <vector>
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/image_overlays.hpp"
#include "gui/widgets/mini_plot.hpp"
#include "gui/widgets/zoom_pan.hpp"
#include "gui/windows/tracked_points.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {
// Map the dragged screen-space rectangle to raw matrix indices (undoing
// fft_shift, clamped to the grid) and write it into the global history-matrix
// region under a solver pause. The region end indices are exclusive.
void commitHistoryRegion( GuiContext& ctx, MatrixPanel& p, ImVec2 img_cursor, ImVec2 img_size ) {
    auto& sys = ctx.solver.system;
    if ( p.image.width <= 0 || p.image.height <= 0 ) return;

    const float uv_size = 1.0f / p.zoom_scale;
    const auto rawIdx = [&]( ImVec2 pt, int w, int h ) {
        const float frac_c = ( pt.x - img_cursor.x ) / img_size.x;
        const float frac_r = ( pt.y - img_cursor.y ) / img_size.y;
        const float u      = std::clamp( p.pan_u + frac_c * uv_size, 0.f, 1.f );
        const float v      = std::clamp( p.pan_v + frac_r * uv_size, 0.f, 1.f );
        const int   ci     = std::max( 0, std::min( w - 1, (int)( u * w ) ) );
        const int   ri     = std::max( 0, std::min( h - 1, (int)( v * h ) ) );
        const int   sc     = p.fft_shift ? ( ci + w / 2 ) % w : ci;
        const int   sr     = p.fft_shift ? ( ri + h / 2 ) % h : ri;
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

    // Done picking: exit the drag mode and make sure the new region is shown.
    // History output is NOT started automatically — the user enables it via the
    // Parameters window toggle.
    p.history_region_pick = false;
    p.show_history_region = true;
}
} // namespace

void renderMatrixPanelImage2D( GuiContext& ctx, MatrixPanel& p, ImVec2 avail ) {
    auto& sys = ctx.solver.system;

    const float full_w = avail.x;
    const float full_h = std::max( 10.f, avail.y );
    float off_x = 0.f, off_y = 0.f;
    ImVec2 img_size( full_w, full_h );
    if ( p.square_aspect && p.image.width > 0 && p.image.height > 0 ) {
        const float aspect = (float)p.image.width / (float)p.image.height;
        const float fit_w  = full_h * aspect;
        if ( fit_w <= full_w ) {
            img_size = ImVec2( fit_w, full_h );
            off_x    = ( full_w - fit_w ) * 0.5f;
        } else {
            img_size = ImVec2( full_w, full_w / aspect );
            off_y    = ( full_h - img_size.y ) * 0.5f;
        }
    }

    if ( !p.image.tex ) return;

    // UV viewport with SFML Y-flip (SFML textures have origin at bottom-left)
    // pan_v=0 → top of image → SFML UV v=1; pan_v=1 → bottom → SFML UV v=0
    const float  uv_size = 1.0f / p.zoom_scale;
    const ImVec2 uv0( p.pan_u,            1.0f - p.pan_v            );
    const ImVec2 uv1( p.pan_u + uv_size,  1.0f - p.pan_v - uv_size );

    const ImTextureID tex_id = p.image.imguiTextureId();

    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 pre_cursor = ImGui::GetCursorScreenPos();

    // Fill letterbox background when square aspect is active
    if ( p.square_aspect )
        dl->AddRectFilled( pre_cursor,
                           ImVec2( pre_cursor.x + full_w, pre_cursor.y + full_h ),
                           ImGui::GetColorU32( ImGuiCol_WindowBg ) );

    ImVec2 img_cursor( pre_cursor.x + off_x, pre_cursor.y + off_y );
    ImVec2 img_p1( img_cursor.x + img_size.x, img_cursor.y + img_size.y );

    // InvisibleButton covers full layout space; interaction restricted to image bounds
    ImGui::InvisibleButton( "##canvas", ImVec2( full_w, full_h ) );
    const bool is_hovered = ImGui::IsItemHovered();
    const bool is_active  = ImGui::IsItemActive();

    dl->AddImage( tex_id, img_cursor, img_p1, uv0, uv1 );

    // Only interact when mouse is within the actual image (not the letterbox)
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const bool in_image = mouse.x >= img_cursor.x && mouse.x <= img_p1.x
                        && mouse.y >= img_cursor.y && mouse.y <= img_p1.y;

    // ---- Zoom / pan / reset (shared helper) ----
    const float prev_zoom = p.zoom_scale, prev_u = p.pan_u, prev_v = p.pan_v;
    applyZoomPanInteraction( p.zoom_scale, p.pan_u, p.pan_v,
                             img_cursor, img_size,
                             is_hovered, is_active, in_image,
                             /*allow_pan=*/!p.history_region_pick ); // region drag replaces pan

    // ---- Propagate zoom/pan to other linked panels ----
    if ( p.linked_zoom &&
         ( p.zoom_scale != prev_zoom || p.pan_u != prev_u || p.pan_v != prev_v ) ) {
        for ( auto& other : ctx.panels.panels ) {
            if ( &other == &p || !other.linked_zoom ) continue;
            other.zoom_scale = p.zoom_scale;
            other.pan_u      = p.pan_u;
            other.pan_v      = p.pan_v;
        }
    }

    // ---- History matrix region: drag a rectangle on the image ----
    if ( p.history_region_pick && in_image ) {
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

    // ---- History region overlay (global region; drawn on every 2D panel) ----
    if ( p.show_history_region || p.history_region_pick ) {
        const int w = p.image.width, h = p.image.height;
        if ( w > 0 && h > 0 ) {
            const float reg_uv = 1.0f / p.zoom_scale;
            const auto toScreen = [&]( int c, int r ) {
                const float u = ( c + 0.5f ) / (float)w;
                const float v = ( r + 0.5f ) / (float)h;
                return ImVec2( img_cursor.x + ( ( u - p.pan_u ) / reg_uv ) * img_size.x,
                               img_cursor.y + ( ( v - p.pan_v ) / reg_uv ) * img_size.y );
            };
            const auto toDisplay = [&]( int raw_c, int raw_r ) {
                return std::pair<int, int>{ p.fft_shift ? ( raw_c + w / 2 ) % w : raw_c,
                                            p.fft_shift ? ( raw_r + h / 2 ) % h : raw_r };
            };
            // end indices are exclusive — draw over [start, end-1]
            const auto [c0, r0] = toDisplay( (int)sys.history_matrix_start_x, (int)sys.history_matrix_start_y );
            const auto [c1, r1] = toDisplay( std::max( 0, (int)sys.history_matrix_end_x - 1 ),
                                             std::max( 0, (int)sys.history_matrix_end_y - 1 ) );
            ImVec2 s0 = toScreen( c0, r0 );
            ImVec2 s1 = toScreen( c1, r1 );
            // clamp to the visible image
            s0.x = std::clamp( s0.x, img_cursor.x, img_p1.x );
            s0.y = std::clamp( s0.y, img_cursor.y, img_p1.y );
            s1.x = std::clamp( s1.x, img_cursor.x, img_p1.x );
            s1.y = std::clamp( s1.y, img_cursor.y, img_p1.y );
            dl->AddRect( s0, s1, IM_COL32( 255, 200, 80, 255 ), 0.f, 0, 1.5f );
        }
    }

    // ---- Cursor hint ----
    if ( is_hovered && in_image )
        ImGui::SetMouseCursor( p.zoom_scale > 1.001f
                               ? ImGuiMouseCursor_ResizeAll
                               : ImGuiMouseCursor_Arrow );

    // ---- Hover readout (coordinate mapping through zoom/pan) ----
    if ( is_hovered && ctx.matrices.validIndex( p.selected ) ) {
        const auto& desc       = ctx.matrices[p.selected];
        const void* raw        = nullptr;
        const bool  is_complex = desc.isComplex();

        if ( is_complex && desc.complex_mat )
            raw = (const void*)desc.complex_mat->getHostData().data();
        else if ( desc.real_mat )
            raw = (const void*)desc.real_mat->getHostData().data();

        if ( raw ) {
            const ImVec2 mpos   = ImGui::GetMousePos();
            const float  frac_c = ( mpos.x - img_cursor.x ) / img_size.x;
            const float  frac_r = ( mpos.y - img_cursor.y ) / img_size.y;
            const float  cur_uv = 1.0f / p.zoom_scale;
            const float  tex_u  = p.pan_u + frac_c * cur_uv;
            const float  tex_v  = p.pan_v + frac_r * cur_uv;
            const int    ci     = std::max( 0, std::min( p.image.width - 1, (int)( tex_u * p.image.width ) ) );
            const int    ri     = std::max( 0, std::min( p.image.height - 1, (int)( tex_v * p.image.height ) ) );

            const double x_phys = ( ci + 0.5 ) * (double)sys.p.dx - 0.5 * (double)sys.p.L_x;
            const double y_phys = ( ri + 0.5 ) * (double)sys.p.dy - 0.5 * (double)sys.p.L_y;

            const int idx_px = fftShiftIndex( ri, ci, p.image.width, p.image.height, p.fft_shift );
            double val = 0.0;
            if ( is_complex )
                val = complexComponent( ( (const Type::complex*)raw )[idx_px], p.display_mode );
            else
                val = (double)( (const Type::real*)raw )[idx_px];

            ImGui::SetTooltip( "x = %.3f\ny = %.3f\nval = %.4e\nRight click to track", x_phys, y_phys, val );
        }
    }

    // ---- Right-click: add pixel to time-evolution tracker ----
    if ( is_hovered && in_image && ImGui::IsMouseClicked( ImGuiMouseButton_Right ) ) {
        const ImVec2 rmouse  = ImGui::GetMousePos();
        const float  rfrac_c = ( rmouse.x - img_cursor.x ) / img_size.x;
        const float  rfrac_r = ( rmouse.y - img_cursor.y ) / img_size.y;
        const float  rcur_uv = 1.0f / p.zoom_scale;
        const float  rtex_u  = p.pan_u + rfrac_c * rcur_uv;
        const float  rtex_v  = p.pan_v + rfrac_r * rcur_uv;
        const int    rci = std::max( 0, std::min( p.image.width - 1, (int)( rtex_u * p.image.width ) ) );
        const int    rri = std::max( 0, std::min( p.image.height - 1, (int)( rtex_v * p.image.height ) ) );
        // Undo fft_shift so stored coords are always in original-matrix space
        const int    src_ri = p.fft_shift ? ( rri + p.image.height / 2 ) % p.image.height : rri;
        const int    src_ci = p.fft_shift ? ( rci + p.image.width / 2 ) % p.image.width : rci;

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
        ctx.tracked_points.add( std::move( tp ) );
        ctx.windows.tracked_points.open = true;
    }

    // ---- Max-value history overlay (top-right corner, always visible) ----
    if ( !p.hist_max.empty() ) {
        const int total_h  = (int)p.hist_max.size();
        const int window_h = std::min( p.hist_window, total_h );
        const int offset_h = total_h - window_h;
        std::vector<float> maxv( p.hist_max.begin() + offset_h, p.hist_max.end() );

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

    // ---- Minimap overlay (visible only when zoomed in) ----
    if ( p.zoom_scale > 1.01f ) {
        const auto mini = drawMinimap( dl, tex_id, img_cursor, img_p1, img_size,
                                       p.zoom_scale, p.pan_u, p.pan_v );

        // Tracked-point dots in minimap
        auto& tracked = ctx.tracked_points.points;
        for ( int tp_idx = 0; tp_idx < (int)tracked.size(); ++tp_idx ) {
            const auto& mtp = tracked[tp_idx];
            if ( !mtp.enabled || mtp.matrix_idx != p.selected ) continue;
            const int   mdc = p.fft_shift ? ( mtp.col + p.image.width / 2 ) % p.image.width : mtp.col;
            const int   mdr = p.fft_shift ? ( mtp.row + p.image.height / 2 ) % p.image.height : mtp.row;
            const float mu  = ( mdc + 0.5f ) / (float)p.image.width;
            const float mv  = ( mdr + 0.5f ) / (float)p.image.height;
            const float mx  = mini.p0.x + mu * mini.dim;
            const float my  = mini.p0.y + mv * mini.dim;
            if ( mx < mini.p0.x || mx > mini.p1.x || my < mini.p0.y || my > mini.p1.y ) continue;
            float mr, mg, mb;
            ImGui::ColorConvertHSVtoRGB( (float)( tp_idx % 8 ) / 8.0f, 0.85f, 1.0f, mr, mg, mb );
            dl->AddCircleFilled( ImVec2( mx, my ), 2.5f,
                                 IM_COL32( (int)( mr * 255 ), (int)( mg * 255 ), (int)( mb * 255 ), 220 ) );
        }
    }

    // ---- Tracked-point markers overlay ----
    {
        const bool highlight = ctx.windows.tracked_points.ts_hovered;
        auto& tracked = ctx.tracked_points.points;
        for ( int tp_idx = 0; tp_idx < (int)tracked.size(); ++tp_idx ) {
            const auto& tp = tracked[tp_idx];
            if ( !tp.enabled || tp.matrix_idx != p.selected ) continue;

            // Convert stored (original-matrix) coords to display UV,
            // applying fft_shift if the view has it enabled.
            const int   dc = p.fft_shift ? ( tp.col + p.image.width / 2 ) % p.image.width : tp.col;
            const int   dr = p.fft_shift ? ( tp.row + p.image.height / 2 ) % p.image.height : tp.row;
            const float u  = ( dc + 0.5f ) / (float)p.image.width;
            const float v  = ( dr + 0.5f ) / (float)p.image.height;

            // UV → screen using the zoom/pan already in scope
            const float frac_c = ( u - p.pan_u ) / uv_size;
            const float frac_r = ( v - p.pan_v ) / uv_size;
            const float sx = img_cursor.x + frac_c * img_size.x;
            const float sy = img_cursor.y + frac_r * img_size.y;
            if ( sx < img_cursor.x || sx > img_p1.x ||
                 sy < img_cursor.y || sy > img_p1.y ) continue;

            float mr, mg, mb;
            ImGui::ColorConvertHSVtoRGB( (float)( tp_idx % 8 ) / 8.0f, 0.85f, 1.0f, mr, mg, mb );
            const int   alpha = highlight ? 230 : 180;
            const ImU32 col   = IM_COL32( (int)( mr * 255 ), (int)( mg * 255 ), (int)( mb * 255 ), alpha );
            const float arm   = highlight ? 10.f : 7.f;
            const float rad   = highlight ? 7.f : 5.f;
            const float lw    = highlight ? 2.0f : 1.5f;

            dl->AddLine( ImVec2( sx - arm, sy ), ImVec2( sx + arm, sy ), col, lw );
            dl->AddLine( ImVec2( sx, sy - arm ), ImVec2( sx, sy + arm ), col, lw );
            dl->AddCircle( ImVec2( sx, sy ), rad, col, 0, lw );

            if ( highlight ) {
                const ImVec2 tpos( sx + rad + 3.f, sy - 7.f );
                const char*  lbl = tp.label.c_str();
                const ImVec2 tsz = ImGui::CalcTextSize( lbl );
                dl->AddRectFilled( ImVec2( tpos.x - 2.f, tpos.y - 1.f ),
                                   ImVec2( tpos.x + tsz.x + 2.f, tpos.y + tsz.y + 1.f ),
                                   IM_COL32( 0, 0, 0, 160 ) );
                dl->AddText( tpos, col, lbl );
            }
        }
    }

    // ---- Colorbar overlay (right edge of image) ----
    if ( p.show_colorbar && !p.hist_min.empty() ) {
        // Choose the same colormap that the blit used
        auto& cp = ctx.colormaps.resolve( p.colormap_idx, isPhase( p.display_mode ) );
        const double cb_vmax = p.use_manual_range ? p.manual_max : (double)p.hist_max.back();
        const double cb_vmin = p.use_manual_range ? p.manual_min : (double)p.hist_min.back();
        drawColorbar( dl, cp, img_cursor, img_p1, img_size, cb_vmin, cb_vmax );
    }

    // ---- Physical axis tick overlays ----
    if ( p.show_axis_ticks && p.image.width > 0 && p.image.height > 0 )
        drawAxisTicks( dl, img_cursor, img_p1, img_size,
                       p.zoom_scale, p.pan_u, p.pan_v,
                       (float)sys.p.L_x, (float)sys.p.L_y );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
