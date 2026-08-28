#pragma once

#ifdef SFML_RENDER

namespace PHOENIX::Gui {

struct GuiContext;

// "Output" window: the manual "save matrices now" verb and the automatic output
// cadence (--outEvery). Split out of the Control window, which used to carry
// both verbatim.
//
// Listed in BOTH app modes: the cadence is an ordinary parameter and is worth
// setting before a launch. Writing matrices needs a live solver and is disabled
// without one.
class OutputWindow {
   public:
    bool open = true;

    void render( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
