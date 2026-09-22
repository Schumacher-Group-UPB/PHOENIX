#pragma once

#ifdef SFML_RENDER

/**
 * @file shortcuts.hpp
 * @brief Global keyboard-shortcut entry point.
 */

#include <SFML/Window/Keyboard.hpp>

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Apply one key press to the shared shortcut state.
 *
 * Called from every render surface's event loop (the main window and each
 * popout) so the shortcuts work no matter which OS window has focus. Actions
 * that need an active ImGui frame or a solver pause are queued in
 * ctx.shortcuts and executed in the main frame.
 *
 * @param key the pressed key.
 * @param ctx the shared GUI context.
 */
void handleShortcut( sf::Keyboard::Key key, GuiContext& ctx );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
