#pragma once

/**
 * @file menu_bar.hpp
 * @brief Top application menu bar: window toggles and config save/load entries.
 */

#ifdef SFML_RENDER

#include "gui/core/window_dispatch.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Top application menu bar: window toggles and config save/load entries.
 */
class MenuBar {
   public:
    /**
     * @p table drives the Pop out submenu, which mirrors the title-bar popout
     * buttons and keeps the feature reachable for windows that are closed or
     * whose title bar is hidden.
     */
    void render( GuiContext& ctx, const WindowTable& table );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
