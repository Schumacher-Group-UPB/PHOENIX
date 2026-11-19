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
 * @param[in] c [const ImVec4&] Source colour; its RGB is kept.
 * @param[in] a [float] New alpha in [0, 1].
 * @return [ImVec4] @p c with alpha @p a.
 */
inline ImVec4 withAlpha( const ImVec4& c, float a ) {
    return ImVec4( c.x, c.y, c.z, a );
}

/**
 * @brief Linear blend a→b by t (0..1).
 * @param[in] a [const ImVec4&] Start colour, returned at t = 0.
 * @param[in] b [const ImVec4&] End colour, returned at t = 1.
 * @param[in] t [float] Blend factor, nominally in [0, 1]; not clamped.
 * @return [ImVec4] Component-wise interpolation including alpha.
 */
inline ImVec4 mix( const ImVec4& a, const ImVec4& b, float t ) {
    return ImVec4( a.x + ( b.x - a.x ) * t, a.y + ( b.y - a.y ) * t,
                   a.z + ( b.z - a.z ) * t, a.w + ( b.w - a.w ) * t );
}

/**
 * @brief Multiply RGB by @p f (>1 brightens, <1 darkens); alpha unchanged.
 * @param[in] c [const ImVec4&] Source colour.
 * @param[in] f [float] Brightness factor applied to R, G and B.
 * @return [ImVec4] Scaled colour with the original alpha.
 */
inline ImVec4 shade( const ImVec4& c, float f ) {
    return ImVec4( c.x * f, c.y * f, c.z * f, c.w );
}

/**
 * @brief Read one style colour (the single source of theme truth).
 * @param[in] idx [ImGuiCol] ImGui style colour slot.
 * @return [ImVec4] Current value of that slot.
 */
inline ImVec4 styleCol( ImGuiCol idx ) { return ImGui::GetStyleColorVec4( idx ); }

/**
 * @brief Current global style alpha (reduced inside ImGui::BeginDisabled).
 * @return [float] Style alpha in [0, 1].
 */
inline float alpha() { return ImGui::GetStyle().Alpha; }

/**
 * @brief Primary accent (the theme's highlight/check colour).
 * @return [ImVec4] The ImGuiCol_CheckMark colour.
 */
inline ImVec4 accent() { return styleCol( ImGuiCol_CheckMark ); }
/**
 * @brief Brighter variant of accent().
 * @return [ImVec4] Accent brightened by 15 percent.
 */
inline ImVec4 accentBright() { return shade( accent(), 1.15f ); }
/**
 * @brief Deeper variant of accent().
 * @return [ImVec4] Accent darkened by 18 percent.
 */
inline ImVec4 accentDeep() { return shade( accent(), 0.82f ); }

/**
 * @brief Neutral control surface.
 * @return [ImVec4] The ImGuiCol_FrameBg colour.
 */
inline ImVec4 surface() { return styleCol( ImGuiCol_FrameBg ); }
/**
 * @brief Hovered control surface.
 * @return [ImVec4] The ImGuiCol_FrameBgHovered colour.
 */
inline ImVec4 surfaceHi() { return styleCol( ImGuiCol_FrameBgHovered ); }
/**
 * @brief Active (pressed) control surface.
 * @return [ImVec4] The ImGuiCol_FrameBgActive colour.
 */
inline ImVec4 surfaceActive() { return styleCol( ImGuiCol_FrameBgActive ); }
/**
 * @brief Window background.
 * @return [ImVec4] The ImGuiCol_WindowBg colour.
 */
inline ImVec4 windowBg() { return styleCol( ImGuiCol_WindowBg ); }

/**
 * @brief Primary text.
 * @return [ImVec4] The ImGuiCol_Text colour.
 */
inline ImVec4 text() { return styleCol( ImGuiCol_Text ); }
/**
 * @brief Dimmed (disabled) text.
 * @return [ImVec4] The ImGuiCol_TextDisabled colour.
 */
inline ImVec4 textDim() { return styleCol( ImGuiCol_TextDisabled ); }

/**
 * @brief Borders / separators.
 * @return [ImVec4] The ImGuiCol_Border colour.
 */
inline ImVec4 border() { return styleCol( ImGuiCol_Border ); }

/**
 * @brief Card background: window bg lifted toward the frame colour.
 * @return [ImVec4] Blend of window background and surface at 55 percent.
 */
inline ImVec4 cardBg() { return mix( windowBg(), surface(), 0.55f ); }

/**
 * @brief OFF-state switch track.
 * @return [ImVec4] Surface blended 35 percent toward dim text.
 */
inline ImVec4 trackOff() { return mix( surface(), textDim(), 0.35f ); }

/**
 * @brief OFF-state chip background.
 * @return [ImVec4] Surface blended 35 percent toward the window background.
 */
inline ImVec4 chipOff() { return mix( surface(), windowBg(), 0.35f ); }

/**
 * @brief Text colour that reads on top of @p bg (dark text on light fills).
 * @param[in] bg [const ImVec4&] Fill colour the text sits on; luminance above 0.62 selects dark text.
 * @return [ImVec4] Near-black or near-white text colour.
 */
inline ImVec4 contrastOn( const ImVec4& bg ) {
    const float lum = 0.2126f * bg.x + 0.7152f * bg.y + 0.0722f * bg.z;
    return lum > 0.62f ? ImVec4( 0.06f, 0.07f, 0.10f, 1.0f ) : ImVec4( 1.0f, 1.0f, 1.0f, 1.0f );
}

/**
 * @brief Success (green) status colour.
 * @return [ImVec4] Opaque green.
 */
inline ImVec4 success() { return ImVec4( 0.35f, 0.78f, 0.55f, 1.0f ); }
/**
 * @brief Warning (amber) status colour.
 * @return [ImVec4] Opaque amber.
 */
inline ImVec4 warning() { return ImVec4( 0.86f, 0.60f, 0.20f, 1.0f ); }
/**
 * @brief Danger (red) status colour.
 * @return [ImVec4] Opaque red.
 */
inline ImVec4 danger() { return ImVec4( 0.74f, 0.28f, 0.28f, 1.0f ); }

}

#endif
