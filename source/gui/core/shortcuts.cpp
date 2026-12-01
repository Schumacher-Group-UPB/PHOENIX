/**
 * @file shortcuts.cpp
 * @brief Dispatch of one key press to either a direct action or the deferred shortcut flags.
 */

#include "gui/core/shortcuts.hpp"

#ifdef SFML_RENDER

#include "gui/core/gui_context.hpp"
#include "gui/core/solver_control.hpp"

namespace PHOENIX::Gui {

void handleShortcut( sf::Keyboard::Key key, GuiContext& ctx ) {
    for ( const auto& s : kShortcuts ) {
        if ( s.key != key ) continue;
        switch ( s.action ) {
            case ShortcutAction::PauseResume:    ctx.solver_ctl.togglePaused();  break;
            case ShortcutAction::Snapshot:       ctx.shortcuts.snapshot   = true; break;
            case ShortcutAction::TileViews:      ctx.shortcuts.tile       = true; break;
            case ShortcutAction::NewView:        ctx.shortcuts.new_panel  = true; break;
            case ShortcutAction::EnvelopeEditor: ctx.shortcuts.env_editor = true; break;
        }
        return;
    }
}

}

#endif
