#pragma once

/**
 * @file shortcuts_window.hpp
 * @brief "Keyboard Shortcuts" window: the cheat-sheet opened from Help.
 */

#ifdef SFML_RENDER

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Keyboard Shortcuts" window listing the global keys and the main mouse gestures.
 * The key rows are read from kShortcuts, the table handleShortcut() dispatches from, so
 * the sheet cannot drift from the real bindings.
 */
class ShortcutsWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the key table and the mouse-gesture hints.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );
};

}

#endif
