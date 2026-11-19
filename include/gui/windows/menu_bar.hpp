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
     * @brief Draws the menu bar and turns the selected entry into the matching command.
     * Window entries bind to each window's `open` flag, so the checkmark is the
     * window state; only "New Envelope Editor" spawns an instance instead. Layout
     * work is recorded on the context as a pending request and applied at the frame
     * boundary, against the workspace root, because a run's own output directory
     * never contains the default layout. "Load Project" folds into the Setup
     * window's Project tab and stops a live run first; "Benchmarking" stays enabled
     * without live instrumentation so its tooltip can explain why.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] table [const WindowTable&] Windows offered by the "Pop out" submenu.
     * @note @p table drives the Pop out submenu, which mirrors the title-bar popout
     * buttons and keeps the feature reachable for closed windows or ones with a hidden
     * title bar.
     */
    void render( GuiContext& ctx, const WindowTable& table );
};

}

#endif
