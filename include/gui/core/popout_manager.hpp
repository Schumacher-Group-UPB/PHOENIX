#pragma once

#ifdef SFML_RENDER

#include <memory>
#include <string>
#include <vector>

#include "imgui.h"
#include "gui/core/imgui_surface.hpp"
#include "gui/core/window_dispatch.hpp"

namespace PHOENIX::Gui {

struct GuiContext;
class ColormapStore;

// One subwindow living in its own OS window.
struct Popout {
    ImGuiSurface surface;
    std::string  window_id;
};

// Owns the popped-out windows and drives their frames.
//
// ImGui cannot move a window between two independent contexts, so a popout is
// not a dragged-out viewport: the subwindow simply stops being submitted on the
// main surface and starts being submitted, filling the viewport, on its own.
// Docking back is the reverse — ImGui still holds the window's settings, so it
// reappears where it was.
class PopoutManager {
   public:
    // main_surface is restored as the current context after every pump, and is
    // the reference frame for translating ImGui window positions to screen
    // coordinates. colormaps is re-registered into each popout's plot contexts.
    PopoutManager( ImGuiSurface& main_surface, ColormapStore& colormaps )
        : main_( main_surface ), colormaps_( colormaps ) {}

    [[nodiscard]] bool isPoppedOut( const std::string& id ) const;

    // Both are safe to call from inside a frame: the window and context
    // work happens later, in processRequests(). pos/size are the ImGui window's
    // geometry, used to place the new OS window over the one it replaces.
    void requestPopout( std::string id, ImVec2 pos, ImVec2 size );
    void requestDock( std::string id );

    // Renders every popout. Must run AFTER the main surface's display() so the
    // two contexts' frames never interleave, and from inside doFrame() so the
    // paused-loop keeps popouts repainting.
    void pumpAll( GuiContext& ctx, const WindowTable& table );

    // Creates and destroys the requested surfaces. Must run outside any frame.
    void processRequests();

    void shutdown();

    // Ids of the currently popped-out windows (for the menu bar).
    [[nodiscard]] std::vector<std::string> openIds() const;

   private:
    ImGuiSurface&  main_;
    ColormapStore& colormaps_;

    // unique_ptr because sf::RenderWindow is neither copyable nor movable.
    std::vector<std::unique_ptr<Popout>> popouts_;

    struct PendingOpen {
        std::string id;
        ImVec2      pos;
        ImVec2      size;
    };
    std::vector<PendingOpen> to_open_;
    std::vector<std::string> to_close_;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
