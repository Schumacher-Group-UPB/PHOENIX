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
 * @brief The actions a global key can trigger.
 */
enum class ShortcutAction { PauseResume, Snapshot, TileViews, NewView, EnvelopeEditor };

/**
 * @brief One global shortcut: its key, action and the texts menus and the cheat-sheet show.
 */
struct ShortcutInfo {
    sf::Keyboard::Key key;         ///< key that triggers the action.
    ShortcutAction    action;      ///< what the key does.
    const char*       label;       ///< key name shown in menus and the cheat-sheet.
    const char*       description; ///< one-line description of the action.
};

inline constexpr ShortcutInfo kShortcuts[] = {
    { sf::Keyboard::Key::Space, ShortcutAction::PauseResume,    "Space", "Pause or resume the run" },
    { sf::Keyboard::Key::S,     ShortcutAction::Snapshot,       "S",     "Take a snapshot of the running state" },
    { sf::Keyboard::Key::N,     ShortcutAction::NewView,        "N",     "Open a new matrix view" },
    { sf::Keyboard::Key::T,     ShortcutAction::TileViews,      "T",     "Tile the open matrix views" },
    { sf::Keyboard::Key::E,     ShortcutAction::EnvelopeEditor, "E",     "Open a new envelope editor" },
}; ///< The single source of truth for global keys: handleShortcut() dispatches from it, menus and the Keyboard Shortcuts window read it.

/**
 * @brief Key name of an action, for menu accelerator columns.
 * @param[in] action [ShortcutAction] Action to look up.
 * @return [const char*] The key label, or nullptr when the action has no key.
 */
inline const char* shortcutLabel( ShortcutAction action ) {
    for ( const auto& s : kShortcuts )
        if ( s.action == action ) return s.label;
    return nullptr;
}

/**
 * @brief Apply one key press to the shared shortcut state.
 *
 * Called from every render surface's event loop, the main window and each popout, so
 * shortcuts work whichever OS window has focus.
 * The key-to-action mapping is kShortcuts. Pause acts on the solver control alone and
 * is therefore safe from any surface's event loop; every other key only sets a flag
 * that the main frame consumes, because those actions need the main render pass.
 * @param[in] key [sf::Keyboard::Key] Key that was pressed.
 * @param[in,out] ctx [GuiContext&] GUI context whose solver control and shortcut flags are updated.
 * @note Actions needing an active ImGui frame or a solver pause are queued in
 * ctx.shortcuts and executed in the main frame, where both hold.
 */
void handleShortcut( sf::Keyboard::Key key, GuiContext& ctx );

}

#endif
