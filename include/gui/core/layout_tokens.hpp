#pragma once

#ifdef SFML_RENDER

/**
 * @file layout_tokens.hpp
 * @brief Scale-aware size and spacing tokens shared by every GUI window.
 *
 * Widths, button sizes and gaps are written as tokens instead of pixel literals. Every token
 * is defined at the 18 px design font and follows the current font size, so a layout keeps its
 * proportions at any UI scale.
 */

#include "imgui.h"

namespace PHOENIX::Gui::Layout {

constexpr float kDesignFontPx = 18.0f; ///< Font size, in pixels, at which the token values below are specified.

/**
 * @brief Converts a size designed at the base font to the current font size.
 * @param[in] design_px [float] Size in pixels at the 18 px design font.
 * @return [float] The same size at the current font size, so it follows the UI scale.
 */
inline float px( float design_px ) { return design_px * ImGui::GetFontSize() / kDesignFontPx; }

/**
 * @brief Width of a very narrow field (a small integer or a unit combo).
 * @return [float] Width in pixels.
 */
inline float fieldXs() { return px( 72.f ); }
/**
 * @brief Width of a short numeric field.
 * @return [float] Width in pixels.
 */
inline float fieldSm() { return px( 96.f ); }
/**
 * @brief Width of the standard numeric field or combo.
 * @return [float] Width in pixels.
 */
inline float fieldMd() { return px( 120.f ); }
/**
 * @brief Width of a wide field (names, file suffixes, long combos).
 * @return [float] Width in pixels.
 */
inline float fieldLg() { return px( 160.f ); }
/**
 * @brief Width of a text field that holds a short sentence or path fragment.
 * @return [float] Width in pixels.
 */
inline float fieldXl() { return px( 224.f ); }
/**
 * @brief Width of a text field that holds a long value such as an expression or a file name.
 * @return [float] Width in pixels.
 */
inline float fieldXxl() { return px( 280.f ); }

/**
 * @brief Size of a small button (a two-word action).
 * @return [ImVec2] Width scaled, height zero (auto).
 */
inline ImVec2 buttonSm() { return ImVec2( px( 80.f ), 0.f ); }
/**
 * @brief Size of the standard button.
 * @return [ImVec2] Width scaled, height zero (auto).
 */
inline ImVec2 buttonMd() { return ImVec2( px( 110.f ), 0.f ); }
/**
 * @brief Size of a wide button.
 * @return [ImVec2] Width scaled, height zero (auto).
 */
inline ImVec2 buttonLg() { return ImVec2( px( 140.f ), 0.f ); }
/**
 * @brief Size of a button that carries an icon and a sentence-length label.
 * @return [ImVec2] Width scaled, height zero (auto).
 */
inline ImVec2 buttonXl() { return ImVec2( px( 180.f ), 0.f ); }
/**
 * @brief Vertical cell padding of data tables and key-value tables, tighter than the global style so rows stay compact.
 * @return [float] Scaled padding in pixels.
 */
inline float tableCellPadY() { return px( 3.f ); }
/**
 * @brief Vertical gap sizes between groups of widgets.
 */
enum class Space {
    Xs, ///< Hairline gap between a label and its field.
    Sm, ///< Gap between related rows.
    Md, ///< Gap between groups inside a section.
    Lg, ///< Gap between sections.
};

/**
 * @brief Pixel height of a spacing token.
 * @param[in] s [Space] Spacing token.
 * @return [float] Height in pixels at the current font size.
 */
inline float space( Space s ) {
    switch ( s ) {
        case Space::Xs: return px( 2.f );
        case Space::Sm: return px( 4.f );
        case Space::Md: return px( 8.f );
        case Space::Lg: return px( 14.f );
    }
    return 0.f;
}

/**
 * @brief Inserts a vertical gap of a spacing token.
 * @param[in] s [Space] Spacing token.
 */
inline void gap( Space s ) { ImGui::Dummy( ImVec2( 0.f, space( s ) ) ); }

}

#endif
