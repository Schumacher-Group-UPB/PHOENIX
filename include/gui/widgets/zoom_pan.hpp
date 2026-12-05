#pragma once

#ifdef SFML_RENDER

/**
 * @file zoom_pan.hpp
 * @brief Shared zoom/pan interaction and letterbox layout helpers.
 */

#include <algorithm>
#include "imgui.h"

namespace PHOENIX::Gui {

/**
 * @brief Apply scroll-wheel zoom, left-drag pan and double-click reset to a
 * zoom/pan state. @p img_cursor / @p img_size describe the drawn image region in
 * screen space; @p is_hovered / @p is_active / @p in_image come from the
 * InvisibleButton covering the canvas.
 * Panning is skipped on the initial click frame so it cannot steal the click from a
 * handler, and zoom is clamped to [1, 64].
 * @param[in,out] zoom_scale [float&] Zoom factor in [1, 64]; modified by the scroll wheel and by double-click reset.
 * @param[in,out] pan_u [float&] Left edge of the visible region in texture U, in [0, 1 - 1 / zoom_scale].
 * @param[in,out] pan_v [float&] Top edge of the visible region in texture V, in [0, 1 - 1 / zoom_scale].
 * @param[in] img_cursor [ImVec2] Screen position of the image's top-left corner.
 * @param[in] img_size [ImVec2] Image size in pixels.
 * @param[in] is_hovered [bool] True while the mouse is over the canvas item.
 * @param[in] is_active [bool] True while the canvas item is held, which enables drag panning.
 * @param[in] in_image [bool] True when the mouse is inside the image rectangle.
 * @param[in] allow_pan [bool] false suppresses panning, e.g. while a component drag is active.
 */
inline void applyZoomPanInteraction( float& zoom_scale, float& pan_u, float& pan_v,
                                      ImVec2 img_cursor, ImVec2 img_size,
                                      bool is_hovered, bool is_active, bool in_image,
                                      bool allow_pan = true ) {
    const float uv_size = 1.0f / zoom_scale;

    if ( is_hovered && in_image && img_size.x > 0.f && img_size.y > 0.f ) {
        const float wheel = ImGui::GetIO().MouseWheel;
        if ( wheel != 0.0f ) {
            const ImVec2 mouse  = ImGui::GetIO().MousePos;
            const float  frac_c = ( mouse.x - img_cursor.x ) / img_size.x;
            const float  frac_r = ( mouse.y - img_cursor.y ) / img_size.y;
            const float  tex_u  = pan_u + frac_c * uv_size;
            const float  tex_v  = pan_v + frac_r * uv_size;
            const float  factor = ( wheel > 0.f ) ? 1.15f : ( 1.0f / 1.15f );
            zoom_scale = std::clamp( zoom_scale * factor, 1.0f, 64.0f );
            const float new_uv = 1.0f / zoom_scale;
            pan_u = std::clamp( tex_u - frac_c * new_uv, 0.0f, 1.0f - new_uv );
            pan_v = std::clamp( tex_v - frac_r * new_uv, 0.0f, 1.0f - new_uv );
        }
    }

    if ( allow_pan && is_active && in_image && zoom_scale > 1.001f && !ImGui::IsMouseClicked( ImGuiMouseButton_Left )
         && img_size.x > 0.f && img_size.y > 0.f ) {
        const ImVec2 delta  = ImGui::GetIO().MouseDelta;
        const float  cur_uv = 1.0f / zoom_scale;
        pan_u = std::clamp( pan_u - ( delta.x / img_size.x ) * cur_uv, 0.0f, 1.0f - cur_uv );
        pan_v = std::clamp( pan_v - ( delta.y / img_size.y ) * cur_uv, 0.0f, 1.0f - cur_uv );
    }

    if ( is_hovered && in_image && ImGui::IsMouseDoubleClicked( ImGuiMouseButton_Left ) ) {
        zoom_scale = 1.0f;
        pan_u = pan_v = 0.0f;
    }
}

/**
 * @brief On-screen placement of a W×H image inside the available region. With
 * square_aspect the image is letterboxed so grid pixels stay square; the
 * returned cursor offset centers it. Otherwise the image stretches to fill the
 * region.
 */
struct LetterboxLayout {
    ImVec2 cursor_offset; ///< add to the current cursor position before drawing
    ImVec2 img_size;      ///< final on-screen image size
};

/**
 * @brief Compute the letterbox placement for a W×H image in @p avail.
 * @param[in] avail [ImVec2] Available region in pixels.
 * @param[in] img_w [float] Image width: cells, or a length in the unit of @p img_h to keep a physical aspect ratio.
 * @param[in] img_h [float] Image height in the unit of @p img_w.
 * @param[in] square_aspect [bool] True to preserve the aspect ratio img_w:img_h; false stretches to @p avail.
 * @return [LetterboxLayout] Cursor offset and on-screen size; @p avail with no offset when not letterboxed or a dimension is non-positive.
 */
inline LetterboxLayout computeLetterboxLayout( ImVec2 avail, float img_w, float img_h, bool square_aspect ) {
    LetterboxLayout out{ { 0.f, 0.f }, avail };
    if ( !square_aspect || img_w <= 0 || img_h <= 0 ) return out;
    const float scale = std::min( avail.x / img_w, avail.y / img_h );
    out.img_size      = ImVec2( img_w * scale, img_h * scale );
    out.cursor_offset = ImVec2( ( avail.x - out.img_size.x ) * 0.5f, ( avail.y - out.img_size.y ) * 0.5f );
    return out;
}

/**
 * @brief As computeLetterboxLayout(), but reserves a left and bottom margin for
 * axis ticks and labels drawn OUTSIDE the image. The returned cursor_offset already
 * includes @p margin_l.
 * @param[in] avail [ImVec2] Available region in pixels, including the margins.
 * @param[in] img_w [int] Image width in cells.
 * @param[in] img_h [int] Image height in cells.
 * @param[in] square_aspect [bool] True to preserve the cell aspect ratio; false stretches to the inset region.
 * @param[in] margin_l [float] Width in pixels reserved at the left for tick labels.
 * @param[in] margin_b [float] Height in pixels reserved at the bottom for tick labels.
 * @return [LetterboxLayout] Cursor offset (including @p margin_l) and on-screen size of the image.
 */
inline LetterboxLayout computeLetterboxLayoutInset( ImVec2 avail, int img_w, int img_h,
                                                    bool square_aspect,
                                                    float margin_l, float margin_b ) {
    const float inner_w = std::max( 1.f, avail.x - margin_l );
    const float inner_h = std::max( 1.f, avail.y - margin_b );
    LetterboxLayout out = computeLetterboxLayout( ImVec2( inner_w, inner_h ), img_w, img_h, square_aspect );
    out.cursor_offset.x += margin_l;
    return out;
}

}

#endif
