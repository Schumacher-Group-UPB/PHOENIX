#pragma once

#ifdef SFML_RENDER

#include <deque>

namespace PHOENIX::Gui {

struct GuiContext;

// "Control" window (docked top-left): RUN CONTROL ONLY — what the solver is
// doing right now (state, spinner, time, iterations, ms/iteration, ETA),
// pause/resume, stop, and the memory the retained result panels hold.
//
// Snapshots, timeline recording and output used to live here too; they are now
// "Snapshots##snap", "Recording##rec" and "Output##out". The window ID string
// stays "Control##ctrl" — users' imgui.ini dock layouts reference it.
class ControlWindow {
   public:
    void render( GuiContext& ctx );

   private:
    // ---- dt history for the mini-plot ----
    std::deque<float> dt_history_;
    static constexpr int kDtHistMax = 256;

    // ---- ETA / ms-per-iteration rolling-average state ----
    struct RateSample {
        double sim_t;
        double elapsed;
        size_t iterations;
    };
    std::deque<RateSample> rate_history_;
    static constexpr int kRateHistMax = 100;

    // Animation phase for the ImSpinner "running" spinner. ImSpinner's SpinnerDots
    // takes a float* it reads and wraps (negative -> dots); the caller advances it
    // every frame so the thickness wave travels around the dots instead of sitting
    // still at phase 0.
    float spinner_nextdot_ = 0.f;

    void renderRunState( GuiContext& ctx );
    void renderRunButtons( GuiContext& ctx );
    void renderSimulationStats( GuiContext& ctx );
    void renderRetainedMemory( GuiContext& ctx );
    void renderOutput( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
