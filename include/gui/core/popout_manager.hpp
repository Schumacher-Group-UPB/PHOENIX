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

/**
 * @brief One subwindow living in its own OS window.
 */
struct Popout {
    ImGuiSurface surface;   ///< this popout's OS window and UI contexts.
    std::string  window_id; ///< dispatch id of the hosted window.
};

/**
 * @brief Owns the popped-out windows and drives their frames.
 *
 * ImGui cannot move a window between two independent contexts, so a popout is not
 * a dragged-out viewport: the subwindow stops being submitted on the main surface
 * and starts being submitted, filling the viewport, on its own. Docking back is
 * the reverse, and ImGui still holds the window's settings, so it reappears where
 * it was.
 */
class PopoutManager {
   public:
    /**
     * @brief Binds the manager to the main surface and the palette store.
     * @param[in,out] main_surface [ImGuiSurface&] Restored as the current context after every pump, and the
     *        reference frame for translating ImGui window positions to screen
     *        coordinates.
     * @param[in,out] colormaps [ColormapStore&] Re-registered into each popout's plot contexts.
     */
    PopoutManager( ImGuiSurface& main_surface, ColormapStore& colormaps )
        : main_( main_surface ), colormaps_( colormaps ) {}

    /**
     * @brief Whether @p id is currently hosted in its own OS window.
     * @param[in] id [const std::string&] Window id to look up.
     * @return [bool] True when @p id has an OS window.
     */
    [[nodiscard]] bool isPoppedOut( const std::string& id ) const;

    /**
     * @brief Requests that @p id be popped out.
     *
     * Safe to call from inside a frame: the window and context work happens later,
     * in processRequests().
     * @param[in] id [std::string] Id of the window to pop out.
     * @param[in] pos [ImVec2] The ImGui window's geometry, used to place the new OS window
     *        over the one it replaces.
     * @param[in] size [ImVec2] The ImGui window's geometry, used to place the new OS window
     *        over the one it replaces.
     */
    void requestPopout( std::string id, ImVec2 pos, ImVec2 size );

    /**
     * @brief Requests that @p id be docked back. Safe to call from inside a frame.
     * @param[in] id [std::string] Id of the window to dock back.
     */
    void requestDock( std::string id );

    /**
     * @brief Renders every popout on its own surface.
     * Each popout's surface is made current before its events and frame, and brought up to the current UI
     * scale (ImGuiSurface::refreshAppearance()) before its frame opens; the main surface is made
     * current again on every path out. A popout whose dispatch entry is gone docks back rather than
     * lingering as an empty OS window.
     * @param[in,out] ctx [GuiContext&] GUI context shared with the popout's frame.
     * @param[in] table [const WindowTable&] Dispatch table used to draw each popout's window.
     * @note Must run after the main surface's display(), so the two contexts'
     * frames never interleave, and from inside doFrame(), so the paused loop keeps
     * popouts repainting.
     */
    void pumpAll( GuiContext& ctx, const WindowTable& table );

    /**
     * @brief Creates and destroys the surfaces the requests queued during the frame asked for.
     * Runs outside any frame, because creating or destroying a context must not happen while another
     * surface's frame is open. A new OS window is placed over the ImGui window it replaces, whose
     * position is client-relative without multi-viewport.
     */
    void processRequests();

    /**
     * @brief Destroys every popout surface and lands back on the main surface.
     * Popouts go first, since the main surface's destroy() must not run while other contexts are
     * still registered with imgui-SFML, and a per-window Shutdown leaves its "current window"
     * dangling.
     */
    void shutdown();

    /**
     * @brief Ids of the currently popped-out windows (for the menu bar).
     * @return [std::vector<std::string>] Ids of the popped-out windows.
     */
    [[nodiscard]] std::vector<std::string> openIds() const;

   private:
    ImGuiSurface&  main_;      ///< main surface, restored after every pump.
    ColormapStore& colormaps_; ///< palette store re-registered into popouts.

    std::vector<std::unique_ptr<Popout>> popouts_; ///< live popped-out windows; unique_ptr because sf::RenderWindow is neither copyable nor movable.

    /**
     * @brief A popout open request queued for processRequests().
     */
    struct PendingOpen {
        std::string id;   ///< dispatch id to pop out.
        ImVec2      pos;  ///< requested OS-window position.
        ImVec2      size; ///< requested OS-window size.
    };
    std::vector<PendingOpen> to_open_;  ///< popouts queued for processRequests().
    std::vector<std::string> to_close_; ///< dock-backs queued for processRequests().
};

}

#endif
