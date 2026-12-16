#pragma once

#ifdef SFML_RENDER

/**
 * @file mini_plot.hpp
 * @brief Compact polyline mini-plot drawn directly with ImDrawList.
 */

#include <vector>
#include "imgui.h"
#include "gui/core/theme_palette.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Draw a compact polyline mini-plot with a dark background rectangle and
 * an overlay label in the top-left corner. @p p0 / @p p1 are screen-space corners.
 * @param[in,out] dl [ImDrawList*] Draw list the plot is added to.
 * @param[in] p0 [ImVec2] Screen-space top-left corner of the plot rectangle.
 * @param[in] p1 [ImVec2] Screen-space bottom-right corner of the plot rectangle.
 * @param[in] data [const float*] Samples drawn as a polyline, auto-scaled to the plot height.
 * @param[in] n [int] Number of samples in @p data.
 * @param[in] line_col [ImU32] Packed colour of the polyline.
 * @param[in] overlay_text [const char*] Label drawn in the top-left corner, or nullptr.
 */
inline void drawMiniHistPlot( ImDrawList* dl, ImVec2 p0, ImVec2 p1,
                               const float* data, int n, ImU32 line_col,
                               const char* overlay_text ) {
    if ( !dl || n < 2 ) return;
    dl->AddRectFilled( p0, p1, Theme::overlayU32( Theme::Overlay::Scrim, 0.31f ) );

    const float pw  = p1.x - p0.x;
    const float ph  = p1.y - p0.y - ImGui::GetTextLineHeightWithSpacing();
    float vmin = data[0], vmax = data[0];
    for ( int i = 1; i < n; ++i ) {
        if ( data[i] < vmin ) vmin = data[i];
        if ( data[i] > vmax ) vmax = data[i];
    }
    if ( vmax - vmin < 1e-30f ) vmax = vmin + 1.f;

    std::vector<ImVec2> pts( n );
    for ( int i = 0; i < n; ++i )
        pts[i] = ImVec2( p0.x + (float)i / (float)( n - 1 ) * pw,
                         p1.y - ImGui::GetTextLineHeightWithSpacing()
                             - ( data[i] - vmin ) / ( vmax - vmin ) * ph );
    dl->AddPolyline( pts.data(), n, line_col, 0, 1.5f );

    if ( overlay_text )
        dl->AddText( ImVec2( p0.x + 3.f, p0.y + 2.f ), Theme::overlayU32( Theme::Overlay::TextDim ), overlay_text );
}

}

#endif
