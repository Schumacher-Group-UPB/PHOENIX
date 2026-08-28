#pragma once

#ifdef SFML_RENDER

namespace PHOENIX::Gui {

struct GuiContext;

// "Recording" window: arms/disarms the change-timeline recorder and reports how
// many events the timeline holds. Split out of the Control window, which used
// to carry this toggle verbatim.
//
// Listed in BOTH app modes: the recorded timeline outlives the run, so the event
// count stays worth reading after a Stop. Only arming needs a live solver.
class RecordingWindow {
   public:
    bool open = true;

    void render( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
