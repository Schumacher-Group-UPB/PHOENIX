#pragma once

#ifdef SFML_RENDER

/**
 * @file theme_palette.hpp
 * @brief Semantic colour palette for GUI widgets, derived live from the active
 *        ImGui style.
 *
 * Widgets must not hardcode colours: these functions read ImGuiStyle::Colors, so a
 * control follows whichever theme is active. Only success, warning and danger are
 * constants, since ImGui does not name them semantically.
 */

#include "imgui.h"

namespace PHOENIX::Gui::Theme {

/**
 * @brief Same colour with a different alpha.
 * @param[in] c [const ImVec4&] TODO
 * @param[in] a [float] TODO
 * @return [ImVec4] TODO
 */
inline ImVec4 withAlpha( const ImVec4& c, float a ) {
    return ImVec4( c.x, c.y, c.z, a );
}

/**
 * @brief Linear blend a→b by t (0..1).
 * @param[in] a [const ImVec4&] TODO
 * @param[in] b [const ImVec4&] TODO
 * @param[in] t [float] TODO
 * @return [ImVec4] TODO
 */
inline ImVec4 mix( const ImVec4& a, const ImVec4& b, float t ) {
    return ImVec4( a.x + ( b.x - a.x ) * t, a.y + ( b.y - a.y ) * t,
                   a.z + ( b.z - a.z ) * t, a.w + ( b.w - a.w ) * t );
}

/**
 * @brief Multiply RGB by @p f (>1 brightens, <1 darkens); alpha unchanged.
 * @param[in] c [const ImVec4&] TODO
 * @param[in] f [float] TODO
 * @return [ImVec4] TODO
 */
inline ImVec4 shade( const ImVec4& c, float f ) {
    return ImVec4( c.x * f, c.y * f, c.z * f, c.w );
}

/**
 * @brief Read one style colour (the single source of theme truth).
 * @param[in] idx [ImGuiCol] TODO
 * @return [ImVec4] TODO
 */
inline ImVec4 styleCol( ImGuiCol idx ) { return ImGui::GetStyleColorVec4( idx ); }

/**
 * @brief Current global style alpha (reduced inside ImGui::BeginDisabled).
 * @return [float] TODO
 */
inline float alpha() { return ImGui::GetStyle().Alpha; }

/**
 * @brief Primary accent (the theme's highlight/check colour).
 * @return [ImVec4] TODO
 */
inline ImVec4 accent() { return styleCol( ImGuiCol_CheckMark ); }
/**
 * @brief Primary accent (the theme's highlight/check colour).
 * @return [ImVec4] TODO
 */
inline ImVec4 accentBright() { return shade( accent(), 1.15f ); }
/**
 * @brief Primary accent (the theme's highlight/check colour).
 * @return [ImVec4] TODO
 */
inline ImVec4 accentDeep() { return shade( accent(), 0.82f ); }

/**
 * @brief Neutral surfaces.
 * @return [ImVec4] TODO
 */
inline ImVec4 surface() { return styleCol( ImGuiCol_FrameBg ); }
/**
 * @brief Neutral surfaces.
 * @return [ImVec4] TODO
 */
inline ImVec4 surfaceHi() { return styleCol( ImGuiCol_FrameBgHovered ); }
/**
 * @brief Neutral surfaces.
 * @return [ImVec4] TODO
 */
inline ImVec4 surfaceActive() { return styleCol( ImGuiCol_FrameBgActive ); }
/**
 * @brief Neutral surfaces.
 * @return [ImVec4] TODO
 */
inline ImVec4 windowBg() { return styleCol( ImGuiCol_WindowBg ); }

/**
 * @brief Text.
 * @return [ImVec4] TODO
 */
inline ImVec4 text() { return styleCol( ImGuiCol_Text ); }
/**
 * @brief Text.
 * @return [ImVec4] TODO
 */
inline ImVec4 textDim() { return styleCol( ImGuiCol_TextDisabled ); }

/**
 * @brief Borders / separators.
 * @return [ImVec4] TODO
 */
inline ImVec4 border() { return styleCol( ImGuiCol_Border ); }

/**
 * @brief Card background: window bg lifted toward the frame colour.
 * @return [ImVec4] TODO
 */
inline ImVec4 cardBg() { return mix( windowBg(), surface(), 0.55f ); }

/**
 * @brief OFF-state switch track.
 * @return [ImVec4] TODO
 */
inline ImVec4 trackOff() { return mix( surface(), textDim(), 0.35f ); }

/**
 * @brief OFF-state chip background.
 * @return [ImVec4] TODO
 */
inline ImVec4 chipOff() { return mix( surface(), windowBg(), 0.35f ); }

/**
 * @brief Text colour that reads on top of @p bg (dark text on light fills).
 * @param[in] bg [const ImVec4&] TODO
 * @return [ImVec4] TODO
 */
inline ImVec4 contrastOn( const ImVec4& bg ) {
    const float lum = 0.2126f * bg.x + 0.7152f * bg.y + 0.0722f * bg.z;
    return lum > 0.62f ? ImVec4( 0.06f, 0.07f, 0.10f, 1.0f ) : ImVec4( 1.0f, 1.0f, 1.0f, 1.0f );
}

/**
 * @brief TODO
 * @return [ImVec4] TODO
 */
inline ImVec4 success() { return ImVec4( 0.35f, 0.78f, 0.55f, 1.0f ); }
/**
 * @brief TODO
 * @return [ImVec4] TODO
 */
inline ImVec4 warning() { return ImVec4( 0.86f, 0.60f, 0.20f, 1.0f ); }
/**
 * @brief TODO
 * @return [ImVec4] TODO
 */
inline ImVec4 danger() { return ImVec4( 0.74f, 0.28f, 0.28f, 1.0f ); }

}

#endif
