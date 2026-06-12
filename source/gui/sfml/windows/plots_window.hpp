#pragma once

#ifdef SFML_RENDER

#include "source/gui/sfml/panels/matrix_panel_state.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// "Plots" window: max-value history of every open matrix panel.
class PlotsWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

   private:
    int hist_window_ = MatrixPanel::kMaxHist;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
