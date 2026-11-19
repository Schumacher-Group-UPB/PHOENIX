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
 * Called from every render surface's event loop, the main window and each popout, so
 * shortcuts work whichever OS window has focus.
 * Pause acts on the solver control alone and is therefore safe from any
 * surface's event loop; every other key only sets a flag that the main frame
 * consumes, because those actions need the main render pass.
 * @param[in] key [sf::Keyboard::Key] Key that was pressed.
 * @param[in,out] ctx [GuiContext&] GUI context whose solver control and shortcut flags are updated.
 * @note Actions needing an active ImGui frame or a solver pause are queued in
 * ctx.shortcuts and executed in the main frame, where both hold.
 */
void handleShortcut( sf::Keyboard::Key key, GuiContext& ctx );

}

#endif
