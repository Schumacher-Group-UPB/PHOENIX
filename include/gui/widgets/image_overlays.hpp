#pragma once

#ifdef SFML_RENDER

/**
 * @file image_overlays.hpp
 * @brief Overlay drawing helpers shared by matrix panels and envelope preview.
 *
 * All coordinates are screen-space; img_cursor/img_p1 are the corners of the
 * drawn image.
 */

#include <algorithm>
#include <cstdio>
#include "imgui.h"
#include "implot.h"
#include "misc/colormap.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Data row -> vertical texture coordinate, for the matrix-image family.
 *
 * THE single place the matrix view's orientation convention lives. Matrix layers
 * (the 2D panel, the envelope preview, the snapshot comparison) upload their
 * texels with data row 0 first (row 0 = physical y = -L/2) and then draw the
 * quad V-flipped, so on screen row 0 is the BOTTOM of the image and +y points
 * up. Every overlay, hit test, region picker and readout therefore has to go
 * through these two helpers:
 *
 *   screen V (0 = top of the image) = rowToScreenV( row, height )
 *   data row                       = screenVToRow( v, height )
 *
 * (Before the PixelImage refactor from an sf::RenderTexture to a plain
 * sf::Texture these lived implicitly in the render-texture V inversion; keeping
 * them here means the image and the overlays cannot drift again.)
 */
[[nodiscard]] inline float rowToScreenV( int row, int height ) {
    if ( height <= 0 ) return 0.f;
    return 1.0f - ( (float)row + 0.5f ) / (float)height;
}

/** @brief Screen V (0 = top of the image) -> data row, clamped to the grid. */
[[nodiscard]] inline int screenVToRow( float v, int height ) {
    if ( height <= 0 ) return 0;
    const int r = (int)( ( 1.0f - v ) * (float)height );
    return std::clamp( r, 0, height - 1 );
}

/**
 * @brief Minimap geometry returned by the overlay helpers, so callers can draw extra
 * markers on top (e.g. tracked-point dots).
 */
struct MinimapRect {
    ImVec2 p0, p1;    ///< screen-space corners of the minimap.
    float  dim = 0.f; ///< minimap side length in pixels.
};

/**
 * @brief Minimap (top-right corner): full-texture thumbnail with a viewport
 * rectangle showing the currently visible region.
 */
inline MinimapRect drawMinimap( ImDrawList* dl, ImTextureID tex_id,
                                 ImVec2 img_cursor, ImVec2 img_p1, ImVec2 img_size,
                                 float zoom_scale, float pan_u, float pan_v ) {
    const float cur_uv   = 1.0f / zoom_scale;
    const float mini_dim = std::max( 40.0f, std::min( img_size.x, img_size.y ) * 0.20f );
    const float margin   = 8.0f;
    const ImVec2 mini_p0( img_p1.x - mini_dim - margin, img_cursor.y + margin );
    const ImVec2 mini_p1( mini_p0.x + mini_dim,         mini_p0.y + mini_dim );

    dl->AddRectFilled( mini_p0, mini_p1, IM_COL32( 0, 0, 0, 160 ) );
    // Full-texture thumbnail. The quad is drawn V-flipped exactly like the main
    // image, so data row 0 (physical y = -L/2) sits at the BOTTOM here too.
    dl->AddImage( tex_id, mini_p0, mini_p1, ImVec2( 0, 1 ), ImVec2( 1, 0 ) );
    dl->AddRect( mini_p0, mini_p1, IM_COL32( 180, 180, 180, 200 ) );

    // Viewport rectangle showing the currently visible region. Both this
    // thumbnail and the main image are drawn V-flipped, so pan_v (a fraction
    // from the TOP of the image) maps straight onto the thumbnail's y axis.
    const ImVec2 vp_p0( mini_p0.x + pan_u * mini_dim,
                        mini_p0.y + pan_v * mini_dim );
    const ImVec2 vp_p1( mini_p0.x + ( pan_u + cur_uv ) * mini_dim,
                        mini_p0.y + ( pan_v + cur_uv ) * mini_dim );
    dl->AddRect( vp_p0, vp_p1, IM_COL32( 255, 255, 255, 220 ), 0.f, 0, 1.5f );

    return { mini_p0, mini_p1, mini_dim };
}

/**
 * @brief Corner minimap for an ImPlot heatmap (the ImPlot analogue of drawMinimap
 * above): a small nested plot in the top-right corner of the parent plot area
 * showing the FULL data extent, with a viewport rectangle over the currently
 * visible axis range. Call AFTER the parent plot's EndPlot/PopColormap, with
 * `data`/`rows`/`cols`/`vmin`/`vmax` and the physical extent of the heatmap.
 * Pass the full extent as the viewport (vp_*) to degenerate into a plain
 * thumbnail. Returns the minimap's screen rect so callers can draw extra
 * markers on top (e.g. the line cut's current position).
 *
 * The caller must establish a unique ID scope (ImGui::PushID per plot) so the
 * nested "##minimap" plot never collides with a sibling.
 */
inline MinimapRect drawPlotMinimap( const ImVec2& plot_pos, const ImVec2& plot_size,
                                    const float* data, int rows, int cols,
                                    double vmin, double vmax, ImPlotColormap cmap,
                                    double extent_x0, double extent_x1,
                                    double extent_y0, double extent_y1,
                                    double vp_x0, double vp_x1, double vp_y0, double vp_y1 ) {
    const float mini_dim = std::max( 60.0f, std::min( plot_size.x, plot_size.y ) * 0.22f );
    const float margin   = 8.0f;
    const ImVec2 mini_p0( plot_pos.x + plot_size.x - mini_dim - margin,
                          plot_pos.y + margin );

    // The minimap floats over the parent plot's corner, so it must not advance
    // the caller's layout cursor.
    const ImVec2 cursor_before = ImGui::GetCursorPos();
    ImGui::SetCursorScreenPos( mini_p0 );
    if ( ImPlot::BeginPlot( "##minimap", ImVec2( mini_dim, mini_dim ),
                            ImPlotFlags_NoTitle | ImPlotFlags_NoLegend | ImPlotFlags_NoMenus |
                            ImPlotFlags_NoBoxSelect | ImPlotFlags_NoMouseText ) ) {
        ImPlot::SetupAxes( nullptr, nullptr, ImPlotAxisFlags_NoDecorations, ImPlotAxisFlags_NoDecorations );
        ImPlot::SetupAxisLimits( ImAxis_X1, extent_x0, extent_x1, ImPlotCond_Always );
        ImPlot::SetupAxisLimits( ImAxis_Y1, extent_y0, extent_y1, ImPlotCond_Always );
        ImPlot::PushColormap( cmap );
        ImPlot::PlotHeatmap( "##mini_hm", data, rows, cols, vmin, vmax, nullptr,
                             ImPlotPoint( extent_x0, extent_y0 ),
                             ImPlotPoint( extent_x1, extent_y1 ) );
        ImPlot::PopColormap();
        // Viewport rectangle: the currently visible axis range, drawn on top.
        const double xs[5] = { vp_x0, vp_x1, vp_x1, vp_x0, vp_x0 };
        const double ys[5] = { vp_y0, vp_y0, vp_y1, vp_y1, vp_y0 };
        ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 1.f, 1.f, 0.9f ); _s.LineWeight = 1.2f;
        ImPlot::PlotLine( "##mini_vp", xs, ys, 5, _s );
        ImPlot::EndPlot();
    }
    ImGui::SetCursorPos( cursor_before );
    return { mini_p0, ImVec2( mini_p0.x + mini_dim, mini_p0.y + mini_dim ), mini_dim };
}

/**
 * @brief Thin vertical colorbar on the right edge of the image, annotated with
 * the current min/max values.
 */
inline void drawColorbar( ImDrawList* dl, ColorPalette& cp,
                           ImVec2 img_cursor, ImVec2 img_p1, ImVec2 img_size,
                           double vmin, double vmax ) {
    const float bar_w  = 12.f;
    const float bar_h  = img_size.y;
    const float margin = 4.f;
    const ImVec2 bar_p0( img_p1.x + margin, img_cursor.y );
    const ImVec2 bar_p1( bar_p0.x + bar_w,  bar_p0.y + bar_h );
    const int n_steps = (int)bar_h;
    if ( n_steps >= 2 ) {
        for ( int si = 0; si < n_steps; ++si ) {
            const float t0 = 1.0f - (float)si / (float)n_steps;
            const float t1 = 1.0f - (float)( si + 1 ) / (float)n_steps;
            const auto& c0 = cp.getColor( (double)t0 );
            const auto& c1 = cp.getColor( (double)t1 );
            const float y0 = bar_p0.y + (float)si;
            const float y1 = y0 + 1.f;
            dl->AddRectFilledMultiColor(
                ImVec2( bar_p0.x, y0 ), ImVec2( bar_p1.x, y1 ),
                IM_COL32( c0.r, c0.g, c0.b, 255 ),
                IM_COL32( c0.r, c0.g, c0.b, 255 ),
                IM_COL32( c1.r, c1.g, c1.b, 255 ),
                IM_COL32( c1.r, c1.g, c1.b, 255 ) );
        }
    }
    dl->AddRect( bar_p0, bar_p1, IM_COL32( 180, 180, 180, 120 ) );

    char vtxt[32];
    snprintf( vtxt, sizeof( vtxt ), "%.2e", vmax );
    dl->AddText( ImVec2( bar_p0.x, bar_p0.y - ImGui::GetTextLineHeight() ),
                 IM_COL32( 200, 200, 200, 220 ), vtxt );
    snprintf( vtxt, sizeof( vtxt ), "%.2e", vmin );
    dl->AddText( ImVec2( bar_p0.x, bar_p1.y + 2.f ),
                 IM_COL32( 200, 200, 200, 220 ), vtxt );
}

/**
 * @brief Physical coordinate tick marks along the bottom (x) and left (y) edges,
 * mapped through the current zoom/pan.
 */
inline void drawAxisTicks( ImDrawList* dl,
                            ImVec2 img_cursor, ImVec2 img_p1, ImVec2 img_size,
                            float zoom_scale, float pan_u, float pan_v,
                            float L_x, float L_y ) {
    const float tick_len = 5.f;
    const ImU32 tick_col = IM_COL32( 220, 220, 220, 200 );
    const int   n_ticks  = 5;
    const float uv_sz    = 1.0f / zoom_scale;

    // Draw one axis of ticks: fractions 0..1 along the edge, mapped through
    // zoom/pan. `flip` mirrors the row axis (row 0 = top = -L/2).
    const auto drawAxis = [&]( bool horizontal, bool flip, float extent ) {
        for ( int ti = 0; ti <= n_ticks; ++ti ) {
            const float frac  = (float)ti / (float)n_ticks;
            const float vis   = ( frac - ( horizontal ? pan_u : pan_v ) ) / uv_sz;
            if ( vis < 0.f || vis > 1.f ) continue;
            const float pos  = ( horizontal ? img_cursor.x : img_cursor.y )
                             + vis * ( horizontal ? img_size.x : img_size.y );
            const float phys = ( flip ? 1.0f - frac : frac ) * extent - extent * 0.5f;
            if ( horizontal ) {
                dl->AddLine( ImVec2( pos, img_p1.y - tick_len ),
                             ImVec2( pos, img_p1.y ), tick_col, 1.f );
                char lbl[20]; snprintf( lbl, sizeof( lbl ), "%.1f", phys );
                dl->AddText( ImVec2( pos + 2.f, img_p1.y - ImGui::GetTextLineHeight() - 1.f ),
                             tick_col, lbl );
            } else {
                dl->AddLine( ImVec2( img_cursor.x, pos ),
                             ImVec2( img_cursor.x + tick_len, pos ), tick_col, 1.f );
                char lbl[20]; snprintf( lbl, sizeof( lbl ), "%.1f", phys );
                dl->AddText( ImVec2( img_cursor.x + tick_len + 2.f, pos - ImGui::GetTextLineHeight() * 0.5f ),
                             tick_col, lbl );
            }
        }
    };

    // X axis: ticks along the bottom edge
    drawAxis( /*horizontal=*/true,  /*flip=*/false, L_x );
    // Y axis: ticks along the left edge
    drawAxis( /*horizontal=*/false, /*flip=*/true,  L_y );
}

/**
 * @brief Physical coordinate tick marks drawn OUTSIDE the image: X ticks below
 * the bottom edge, Y ticks to the left of the left edge, with the numeric
 * labels beyond the ticks. Callers reserve the matching margins with
 * computeLetterboxLayoutInset() so the labels are not clipped; this keeps the
 * data itself free of overlaid axes (the matrix view's preference).
 */
inline void drawAxisTicksOutside( ImDrawList* dl,
                                  ImVec2 img_cursor, ImVec2 img_p1, ImVec2 img_size,
                                  float zoom_scale, float pan_u, float pan_v,
                                  float L_x, float L_y ) {
    const float tick_len = 5.f;
    const ImU32 tick_col = IM_COL32( 220, 220, 220, 200 );
    const int   n_ticks  = 5;
    const float uv_sz    = 1.0f / zoom_scale;

    // X axis: ticks hang below the image, labels below the ticks.
    for ( int ti = 0; ti <= n_ticks; ++ti ) {
        const float frac = (float)ti / (float)n_ticks;
        const float vis  = ( frac - pan_u ) / uv_sz;
        if ( vis < 0.f || vis > 1.f ) continue;
        const float pos  = img_cursor.x + vis * img_size.x;
        const float phys = frac * L_x - L_x * 0.5f;
        dl->AddLine( ImVec2( pos, img_p1.y ), ImVec2( pos, img_p1.y + tick_len ), tick_col, 1.f );
        char lbl[20]; snprintf( lbl, sizeof( lbl ), "%.1f", phys );
        const float tw = ImGui::CalcTextSize( lbl ).x;
        dl->AddText( ImVec2( pos - tw * 0.5f, img_p1.y + tick_len + 1.f ), tick_col, lbl );
    }

    // Y axis: ticks stick out left of the image, labels right-aligned beyond.
    for ( int ti = 0; ti <= n_ticks; ++ti ) {
        const float frac = (float)ti / (float)n_ticks;
        const float vis  = ( frac - pan_v ) / uv_sz;
        if ( vis < 0.f || vis > 1.f ) continue;
        const float pos  = img_cursor.y + vis * img_size.y;
        const float phys = ( 1.0f - frac ) * L_y - L_y * 0.5f;
        dl->AddLine( ImVec2( img_cursor.x - tick_len, pos ), ImVec2( img_cursor.x, pos ), tick_col, 1.f );
        char lbl[20]; snprintf( lbl, sizeof( lbl ), "%.1f", phys );
        const float tw = ImGui::CalcTextSize( lbl ).x;
        dl->AddText( ImVec2( img_cursor.x - tick_len - 2.f - tw,
                             pos - ImGui::GetTextLineHeight() * 0.5f ), tick_col, lbl );
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
