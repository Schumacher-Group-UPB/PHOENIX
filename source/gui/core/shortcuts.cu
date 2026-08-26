#include "gui/core/shortcuts.hpp"

#ifdef SFML_RENDER

#include "gui/core/gui_context.hpp"
#include "gui/core/solver_control.hpp"

namespace PHOENIX::Gui {

void handleShortcut( sf::Keyboard::Key key, GuiContext& ctx ) {
    switch ( key ) {
        // Pausing touches only the solver control, so it can run from any
        // surface's event loop. The rest need the main frame.
        case sf::Keyboard::Key::Space: ctx.solver_ctl.togglePaused();  break;
        case sf::Keyboard::Key::S:     ctx.shortcuts.snapshot   = true; break;
        case sf::Keyboard::Key::T:     ctx.shortcuts.tile       = true; break;
        case sf::Keyboard::Key::N:     ctx.shortcuts.new_panel  = true; break;
        case sf::Keyboard::Key::E:     ctx.shortcuts.env_editor = true; break;
        default: break;
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
