#pragma once

#ifdef SFML_RENDER

#include <string>

namespace PHOENIX::Gui {

struct GuiContext;

// "Benchmarking" window: per-kernel timing breakdown and history plots
// fed by the TimeIt instrumentation.
class BenchmarkWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

   private:
    int         hist_window_  = 256;
    int         selected_key_ = 0;
    bool        overlay_all_  = false;
    std::string export_status_; // result message of the last manual export
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
