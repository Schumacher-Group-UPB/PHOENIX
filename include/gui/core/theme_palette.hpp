#pragma once

#ifdef SFML_RENDER

/**
 * @file theme_palette.hpp
 * @brief Semantic colour palette for GUI widgets, derived live from the active
 *        ImGui style.
 *
 * Widgets must not hardcode colours: these functions read ImGuiStyle::Colors, so a
 * control follows whichever theme is active. Success, warning and danger have a dark and
 * a light variant because ImGui does not name them semantically; overlay() holds the
 * fixed marks drawn over image data and seriesColor() the categorical plot palette.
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
 * @brief Application background: the colour behind the rail, the properties column and the shell chrome.
 * @return [ImVec4] The ImGuiCol_MenuBarBg colour.
 */
inline ImVec4 appBg() { return styleCol( ImGuiCol_MenuBarBg ); }

/**
 * @brief Card background: the surface of section cards and list bodies.
 * @return [ImVec4] The ImGuiCol_ChildBg colour.
 */
inline ImVec4 cardBg() { return styleCol( ImGuiCol_ChildBg ); }

/**
 * @brief Standard button fill.
 * @return [ImVec4] The ImGuiCol_Button colour.
 */
inline ImVec4 buttonFill() { return styleCol( ImGuiCol_Button ); }

/**
 * @brief Soft accent wash behind selected rows, active rail tabs and toggled-on buttons.
 * @return [ImVec4] Accent at 16 percent alpha.
 */
inline ImVec4 accentSoft() { return withAlpha( accent(), 0.16f ); }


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
 * @brief True when the active style is a light theme (window background luminance above one half).
 * @return [bool] Whether status and overlay colours should use their darker light-theme variants.
 */
inline bool isLight() {
    const ImVec4 bg = windowBg();
    return 0.2126f * bg.x + 0.7152f * bg.y + 0.0722f * bg.z > 0.5f;
}

/**
 * @brief Success (green) status colour, darker on a light theme so it keeps contrast.
 * @return [ImVec4] Opaque green.
 */
inline ImVec4 success() { return isLight() ? ImVec4( 0.10f, 0.52f, 0.30f, 1.0f ) : ImVec4( 0.298f, 0.765f, 0.541f, 1.0f ); }
/**
 * @brief Warning (amber) status colour, darker on a light theme so it keeps contrast.
 * @return [ImVec4] Opaque amber.
 */
inline ImVec4 warning() { return isLight() ? ImVec4( 0.74f, 0.44f, 0.02f, 1.0f ) : ImVec4( 0.898f, 0.663f, 0.294f, 1.0f ); }
/**
 * @brief Danger (red) status colour, darker on a light theme so it keeps contrast.
 * @return [ImVec4] Opaque red.
 */
inline ImVec4 danger() { return isLight() ? ImVec4( 0.78f, 0.16f, 0.16f, 1.0f ) : ImVec4( 0.878f, 0.376f, 0.310f, 1.0f ); }
/**
 * @brief Information (blue) status colour, darker on a light theme so it keeps contrast.
 * @return [ImVec4] Opaque blue.
 */
inline ImVec4 info() { return isLight() ? ImVec4( 0.12f, 0.38f, 0.78f, 1.0f ) : ImVec4( 0.416f, 0.659f, 1.0f, 1.0f ); }

/**
 * @brief Marks that a fixed-size layout quantity is expressed in ems.
 * One em is the current font size, which already carries the UI scale, so a width written as
 * `em( 6 )` is the same number of characters wide at every scale.
 * @param[in] n [float] Size in ems.
 * @return [float] Size in pixels at the current font size.
 */
inline float em( float n ) { return n * ImGui::GetFontSize(); }

/**
 * @brief Categorical colour of series @p i; the palette cycles after eight entries.
 * @param[in] i [int] Series index; negative indices wrap too.
 * @param[in] a [float] Alpha in [0, 1].
 * @return [ImVec4] A colour distinguishable from its neighbours on both themes (darkened on light).
 */
inline ImVec4 seriesColor( int i, float a = 1.0f ) {
    static const ImVec4 kPalette[8] = {
        ImVec4( 0.35f, 0.70f, 1.00f, 1.f ), ImVec4( 1.00f, 0.70f, 0.35f, 1.f ),
        ImVec4( 0.40f, 0.85f, 0.55f, 1.f ), ImVec4( 0.90f, 0.45f, 0.75f, 1.f ),
        ImVec4( 0.95f, 0.85f, 0.35f, 1.f ), ImVec4( 0.55f, 0.80f, 0.85f, 1.f ),
        ImVec4( 0.75f, 0.55f, 0.95f, 1.f ), ImVec4( 0.90f, 0.45f, 0.40f, 1.f ),
    };
    const ImVec4 c = kPalette[( ( i % 8 ) + 8 ) % 8];
    return withAlpha( isLight() ? shade( c, 0.72f ) : c, a );
}

/**
 * @brief Semantic roles of marks drawn on top of image data (heatmaps, line cuts, minimaps).
 * Image content is not themed, so these colours do not follow the window style; they are
 * defined once here so every panel marks the same thing the same way.
 */
enum class Overlay {
    Selection, ///< Amber: the active selection, region or tracked mark.
    Probe,     ///< Cyan: viewport frames and probe markers.
    Anchor,    ///< Green: topology anchors and tracked-point labels.
    Positive,  ///< Red: positive vortex charge.
    Negative,  ///< Blue: negative vortex charge.
    Scrim,     ///< Translucent black behind overlay text.
    Text,      ///< Near-white overlay text.
    Guide,     ///< White cursor and guide lines.
    GuideEdge, ///< Black outline under a guide line, so it reads on bright and dark data.
    Frame,     ///< Grey frame, minimap border and tick marks.
    TextDim,   ///< Grey colour-bar labels.
};

/**
 * @brief Colour of an overlay role.
 * @param[in] role [Overlay] Which mark is drawn.
 * @param[in] a [float] Alpha in [0, 1], or a negative value for the role's default alpha.
 * @return [ImVec4] The role colour.
 */
inline ImVec4 overlay( Overlay role, float a = -1.0f ) {
    ImVec4 c;
    switch ( role ) {
        case Overlay::Selection: c = ImVec4( 1.00f, 0.78f, 0.31f, 0.92f ); break;
        case Overlay::Probe:     c = ImVec4( 0.35f, 0.82f, 1.00f, 0.92f ); break;
        case Overlay::Anchor:    c = ImVec4( 0.47f, 1.00f, 0.63f, 0.92f ); break;
        case Overlay::Positive:  c = ImVec4( 1.00f, 0.31f, 0.31f, 0.90f ); break;
        case Overlay::Negative:  c = ImVec4( 0.35f, 0.59f, 1.00f, 0.90f ); break;
        case Overlay::Scrim:     c = ImVec4( 0.00f, 0.00f, 0.00f, 0.68f ); break;
        case Overlay::Text:      c = ImVec4( 1.00f, 1.00f, 1.00f, 0.92f ); break;
        case Overlay::Guide:     c = ImVec4( 1.00f, 1.00f, 1.00f, 1.00f ); break;
        case Overlay::GuideEdge: c = ImVec4( 0.00f, 0.00f, 0.00f, 1.00f ); break;
        case Overlay::Frame:     c = ImVec4( 0.71f, 0.71f, 0.71f, 0.55f ); break;
        case Overlay::TextDim:   c = ImVec4( 0.78f, 0.78f, 0.78f, 0.86f ); break;
    }
    return a < 0.0f ? c : withAlpha( c, a );
}

/**
 * @brief Outline and label colour of a refinement level, so x2, x4, x8 zones read apart on every colormap.
 * Like the Overlay roles it is not themed (the image underneath is not); marks of this colour are drawn over a black edge.
 * @param[in] level [int] Refinement level `>= 1`; the colours cycle after four levels.
 * @param[in] a [float] Alpha in [0, 1], or a negative value for the default alpha.
 * @return [ImVec4] Cyan (x2), magenta (x4), green (x8) or orange (x16).
 */
inline ImVec4 zoneLevelColor( int level, float a = -1.0f ) {
    static const ImVec4 kLevels[4] = {
        ImVec4( 0.35f, 0.82f, 1.00f, 0.95f ), ImVec4( 1.00f, 0.45f, 0.85f, 0.95f ),
        ImVec4( 0.47f, 1.00f, 0.63f, 0.95f ), ImVec4( 1.00f, 0.70f, 0.30f, 0.95f ),
    };
    const ImVec4 c = kLevels[( ( level - 1 ) % 4 + 4 ) % 4];
    return a < 0.0f ? c : withAlpha( c, a );
}

/**
 * @brief Packed draw-list colour of an overlay role.
 * @param[in] role [Overlay] Which mark is drawn.
 * @param[in] a [float] Alpha in [0, 1], or a negative value for the role's default alpha.
 * @return [ImU32] The colour for ImDrawList calls.
 */
inline ImU32 overlayU32( Overlay role, float a = -1.0f ) {
    return ImGui::ColorConvertFloat4ToU32( overlay( role, a ) );
}

}

#endif
