#pragma once

#ifdef SFML_RENDER

#include <string>
#include <vector>

namespace PHOENIX {
class SystemParameters;
}

namespace PHOENIX::Gui {

struct GuiContext;

// "Runstring" window: read-only view of the CLI string reproducing the
// current system state, with refresh and copy-to-clipboard.
class RunstringWindow {
   public:
    bool open = false;

    // Re-cache the runstring from the current system state.
    void refresh( SystemParameters& system );

    void render( GuiContext& ctx );

   private:
    std::string       cache_;
    std::vector<char> buf_; // ImGui requires a writable buffer even for read-only text
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
