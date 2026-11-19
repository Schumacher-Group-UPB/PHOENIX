#pragma once

#ifdef SFML_RENDER

/**
 * @file app_icon.hpp
 * @brief Applies the embedded PHOENIX logo as an OS window icon.
 */

namespace sf { class WindowBase; }

namespace PHOENIX::Gui {

/**
 * @brief Decodes the embedded logo once and applies it as @p window's icon.
 *
 * Safe for every OS window: the decode is cached in a function-local static, so N
 * windows cost one decode. A decode failure warns and leaves the default icon in
 * place; it never aborts.
 * The logo is decoded on the first call and kept in a function-local static, so every OS window
 * reuses one decode and the pixels stay alive for the process lifetime.
 * @param[in,out] window [sf::WindowBase&] Window whose icon is set.
 */
void applyAppIcon( sf::WindowBase& window );

}

#endif
