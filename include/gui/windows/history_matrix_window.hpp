#pragma once

#ifdef SFML_RENDER

#include "imgui.h"

namespace PHOENIX::Gui {

struct GuiContext;

// "History Matrix" window: the history-matrix output toggle, the region
// selection, grid subsampling and the output cadence. Split out of the
// Parameters window so all history configuration lives in one place.
class HistoryMatrixWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

   private:
    // Animation phase for the ImSpinner active-history indicator; advanced each
    // frame while drawing so the thickness wave travels (see ControlWindow).
    float spinner_nextdot_ = 0.f;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
