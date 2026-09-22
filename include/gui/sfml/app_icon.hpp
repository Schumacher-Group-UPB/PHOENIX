#pragma once

#ifdef SFML_RENDER

/**
 * @file app_icon.hpp
 * @brief Applies the embedded PHOENIX logo as an OS window icon.
 */

namespace sf { class WindowBase; }

namespace PHOENIX::Gui {

/**
 * @brief Decode the embedded logo once and apply it as `window`'s icon. Safe to call
 * for every OS window; the decode is cached in a function-local static, so N
 * windows cost one decode. On decode failure it warns and leaves the default
 * icon in place — never aborts.
 */
void applyAppIcon( sf::WindowBase& window );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
