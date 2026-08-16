#pragma once

#ifdef SFML_RENDER

#include <algorithm>
#include <cstdio>
#include "imgui.h"
#include "misc/colormap.hpp"

namespace PHOENIX::Gui {

// Overlay drawing helpers shared by the matrix panels and the envelope
// editor preview. All coordinates are screen-space; img_cursor/img_p1 are
// the corners of the drawn image.

// Minimap (top-right corner): full-texture thumbnail with a viewport
// rectangle showing the currently visible region. Returns the minimap
// corners so callers can draw extra markers (e.g. tracked-point dots).
struct MinimapRect {
    ImVec2 p0, p1;
    float  dim = 0.f;
};

inline MinimapRect drawMinimap( ImDrawList* dl, ImTextureID tex_id,
                                 ImVec2 img_cursor, ImVec2 img_p1, ImVec2 img_size,
                                 float zoom_scale, float pan_u, float pan_v ) {
    const float cur_uv   = 1.0f / zoom_scale;
    const float mini_dim = std::max( 40.0f, std::min( img_size.x, img_size.y ) * 0.20f );
    const float margin   = 8.0f;
    const ImVec2 mini_p0( img_p1.x - mini_dim - margin, img_cursor.y + margin );
    const ImVec2 mini_p1( mini_p0.x + mini_dim,         mini_p0.y + mini_dim );

    dl->AddRectFilled( mini_p0, mini_p1, IM_COL32( 0, 0, 0, 160 ) );
    // Full-texture thumbnail (Y-flipped to match main view orientation)
    dl->AddImage( tex_id, mini_p0, mini_p1, ImVec2( 0, 1 ), ImVec2( 1, 0 ) );
    dl->AddRect( mini_p0, mini_p1, IM_COL32( 180, 180, 180, 200 ) );

    // Viewport rectangle showing the currently visible region
    const ImVec2 vp_p0( mini_p0.x + pan_u * mini_dim,
                        mini_p0.y + pan_v * mini_dim );
    const ImVec2 vp_p1( mini_p0.x + ( pan_u + cur_uv ) * mini_dim,
                        mini_p0.y + ( pan_v + cur_uv ) * mini_dim );
    dl->AddRect( vp_p0, vp_p1, IM_COL32( 255, 255, 255, 220 ), 0.f, 0, 1.5f );

    return { mini_p0, mini_p1, mini_dim };
}

// Thin vertical colorbar on the right edge of the image, annotated with
// the current min/max values.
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

    // Annotate top (max) and bottom (min)
    char vtxt[32];
    snprintf( vtxt, sizeof( vtxt ), "%.2e", vmax );
    dl->AddText( ImVec2( bar_p0.x, bar_p0.y - ImGui::GetTextLineHeight() ),
                 IM_COL32( 200, 200, 200, 220 ), vtxt );
    snprintf( vtxt, sizeof( vtxt ), "%.2e", vmin );
    dl->AddText( ImVec2( bar_p0.x, bar_p1.y + 2.f ),
                 IM_COL32( 200, 200, 200, 220 ), vtxt );
}

// Physical coordinate tick marks along the bottom (x) and left (y) edges,
// mapped through the current zoom/pan.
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

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
