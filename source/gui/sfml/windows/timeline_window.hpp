#pragma once

#ifdef SFML_RENDER

#include <string>
#include <vector>

namespace PHOENIX::Gui {

struct GuiContext;

class TimelineWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

   private:
    char export_path_buf_[512] = {};
    int  selected_event_       = -1;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
