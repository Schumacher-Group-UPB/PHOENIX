#pragma once

#ifdef SFML_RENDER

/**
 * @file popout_manager.hpp
 * @brief Owns the popped-out subwindows and drives their frames.
 */

#include <memory>
#include <string>
#include <vector>

#include "imgui.h"
#include "gui/core/imgui_surface.hpp"
#include "gui/core/window_dispatch.hpp"

namespace PHOENIX::Gui {

struct GuiContext;
class ColormapStore;

/** @brief One subwindow living in its own OS window. */
struct Popout {
    ImGuiSurface surface;   ///< this popout's OS window and UI contexts.
    std::string  window_id; ///< dispatch id of the hosted window.
};

/**
 * @brief Owns the popped-out windows and drives their frames.
 *
 * ImGui cannot move a window between two independent contexts, so a popout is
 * not a dragged-out viewport: the subwindow simply stops being submitted on the
 * main surface and starts being submitted, filling the viewport, on its own.
 * Docking back is the reverse — ImGui still holds the window's settings, so it
 * reappears where it was.
 */
class PopoutManager {
   public:
    /**
     * @brief main_surface is restored as the current context after every pump, and is
     * the reference frame for translating ImGui window positions to screen
     * coordinates. colormaps is re-registered into each popout's plot contexts.
     */
    PopoutManager( ImGuiSurface& main_surface, ColormapStore& colormaps )
        : main_( main_surface ), colormaps_( colormaps ) {}

    /** @brief Whether @p id is currently hosted in its own OS window. */
    [[nodiscard]] bool isPoppedOut( const std::string& id ) const;

    /**
     * @brief Request that @p id be popped out. Safe to call from inside a frame: the
     * window and context work happens later, in processRequests(). pos/size are
     * the ImGui window's geometry, used to place the new OS window over the one
     * it replaces.
     */
    void requestPopout( std::string id, ImVec2 pos, ImVec2 size );

    /** @brief Request that @p id be docked back. Safe to call from inside a frame. */
    void requestDock( std::string id );

    /**
     * @brief Renders every popout. Must run AFTER the main surface's display() so the
     * two contexts' frames never interleave, and from inside doFrame() so the
     * paused-loop keeps popouts repainting.
     */
    void pumpAll( GuiContext& ctx, const WindowTable& table );

    /** @brief Creates and destroys the requested surfaces. Must run outside any frame. */
    void processRequests();

    /** @brief Destroy all popout surfaces. */
    void shutdown();

    /** @brief Ids of the currently popped-out windows (for the menu bar). */
    [[nodiscard]] std::vector<std::string> openIds() const;

   private:
    ImGuiSurface&  main_;      ///< main surface, restored after every pump.
    ColormapStore& colormaps_; ///< palette store re-registered into popouts.

    // unique_ptr because sf::RenderWindow is neither copyable nor movable.
    std::vector<std::unique_ptr<Popout>> popouts_; ///< live popped-out windows.

    /** @brief A popout open request queued for processRequests(). */
    struct PendingOpen {
        std::string id;   ///< dispatch id to pop out.
        ImVec2      pos;  ///< requested OS-window position.
        ImVec2      size; ///< requested OS-window size.
    };
    std::vector<PendingOpen> to_open_;  ///< popouts queued for processRequests().
    std::vector<std::string> to_close_; ///< dock-backs queued for processRequests().
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
