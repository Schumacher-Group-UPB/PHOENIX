#pragma once

/**
 * @file timeline_window.hpp
 * @brief "Timeline" window: view and export the recorded parameter-change events.
 */

#ifdef SFML_RENDER

#include <string>
#include <vector>

namespace PHOENIX::Gui {

struct GuiContext;

/** @brief "Timeline" window. */
class TimelineWindow {
   public:
    bool open = false; ///< whether the window is open

    /** @brief Render the Timeline window body. */
    void render( GuiContext& ctx );

   private:
    char export_path_buf_[512] = {}; ///< export path edit buffer
    int  selected_event_       = -1; ///< index of the selected event, or -1
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
