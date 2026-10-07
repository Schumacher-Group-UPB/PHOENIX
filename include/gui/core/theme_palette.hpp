#pragma once

#ifdef SFML_RENDER

/**
 * @file theme_palette.hpp
 * @brief Semantic colour palette for GUI widgets, derived live from the active
 *        ImGui style.
 *
 * The point of this header is that NO widget hardcodes a colour any more. Every
 * component reads its colours here, and these functions read the current
 * ImGuiStyle::Colors, so a control automatically follows whichever theme is
 * active (the built-in PHOENIX theme, the vendored Spectrum theme, or any future
 * runtime theme). This is what lets the old hardcoded green ON/OFF switch take
 * on the theme's accent.
 *
 * Only colours ImGui itself does not name semantically (success / warning /
 * danger) are constants, kept in one place so a future theme can override them.
 */

#include "imgui.h"

namespace PHOENIX::Gui::Theme {

/** @brief Same colour with a different alpha. */
inline ImVec4 withAlpha( const ImVec4& c, float a ) {
    return ImVec4( c.x, c.y, c.z, a );
}

/** @brief Linear blend a→b by t (0..1). */
inline ImVec4 mix( const ImVec4& a, const ImVec4& b, float t ) {
    return ImVec4( a.x + ( b.x - a.x ) * t, a.y + ( b.y - a.y ) * t,
                   a.z + ( b.z - a.z ) * t, a.w + ( b.w - a.w ) * t );
}

/** @brief Multiply RGB by @p f (>1 brightens, <1 darkens); alpha unchanged. */
inline ImVec4 shade( const ImVec4& c, float f ) {
    return ImVec4( c.x * f, c.y * f, c.z * f, c.w );
}

/** @brief Read one style colour (the single source of theme truth). */
inline ImVec4 styleCol( ImGuiCol idx ) { return ImGui::GetStyleColorVec4( idx ); }

/** @brief Current global style alpha (reduced inside ImGui::BeginDisabled). */
inline float alpha() { return ImGui::GetStyle().Alpha; }

// --- core roles -----------------------------------------------------------------
/** @brief Primary accent (the theme's highlight/check colour). */
inline ImVec4 accent() { return styleCol( ImGuiCol_CheckMark ); }
inline ImVec4 accentBright() { return shade( accent(), 1.15f ); }
inline ImVec4 accentDeep() { return shade( accent(), 0.82f ); }

/** @brief Neutral surfaces. */
inline ImVec4 surface() { return styleCol( ImGuiCol_FrameBg ); }
inline ImVec4 surfaceHi() { return styleCol( ImGuiCol_FrameBgHovered ); }
inline ImVec4 surfaceActive() { return styleCol( ImGuiCol_FrameBgActive ); }
inline ImVec4 windowBg() { return styleCol( ImGuiCol_WindowBg ); }

/** @brief Text. */
inline ImVec4 text() { return styleCol( ImGuiCol_Text ); }
inline ImVec4 textDim() { return styleCol( ImGuiCol_TextDisabled ); }

/** @brief Borders / separators. */
inline ImVec4 border() { return styleCol( ImGuiCol_Border ); }

// --- widget-specific roles ------------------------------------------------------
/** @brief Card background: window bg lifted toward the frame colour. */
inline ImVec4 cardBg() { return mix( windowBg(), surface(), 0.55f ); }

/** @brief OFF-state switch track. */
inline ImVec4 trackOff() { return mix( surface(), textDim(), 0.35f ); }

/** @brief OFF-state chip background. */
inline ImVec4 chipOff() { return mix( surface(), windowBg(), 0.35f ); }

/** @brief Text colour that reads on top of @p bg (dark text on light fills). */
inline ImVec4 contrastOn( const ImVec4& bg ) {
    const float lum = 0.2126f * bg.x + 0.7152f * bg.y + 0.0722f * bg.z;
    return lum > 0.62f ? ImVec4( 0.06f, 0.07f, 0.10f, 1.0f ) : ImVec4( 1.0f, 1.0f, 1.0f, 1.0f );
}

// --- semantic signals (not named by ImGui) --------------------------------------
inline ImVec4 success() { return ImVec4( 0.35f, 0.78f, 0.55f, 1.0f ); }
inline ImVec4 warning() { return ImVec4( 0.86f, 0.60f, 0.20f, 1.0f ); }
inline ImVec4 danger() { return ImVec4( 0.74f, 0.28f, 0.28f, 1.0f ); }

} // namespace PHOENIX::Gui::Theme

#endif // SFML_RENDER
