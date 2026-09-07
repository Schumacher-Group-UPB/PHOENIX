#pragma once

#ifdef SFML_RENDER

#include <deque>

namespace PHOENIX::Gui {

struct GuiContext;

// "Control" window (docked top-left): RUN CONTROL ONLY — what the solver is
// doing right now (state, spinner, time, iterations, ms/iteration, ETA),
// pause/resume, stop, and the memory the retained result panels hold.
//
// Snapshots, timeline recording and the output cadence were split out of this
// window into the Snapshots, Timeline and Parameters windows respectively. The
// window ID string stays "Control##ctrl" — users' imgui.ini dock layouts
// reference it.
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

    // Animation phase for the ImSpinner dot ring at the head of the control row.
    // ImSpinner's SpinnerDots takes a float* it reads and wraps (negative -> dots);
    // the caller advances it every frame — briskly while the solver steps, slowly
    // while it is paused, so the spinner idles instead of stopping.
    float spinner_nextdot_ = 0.f;

    // Accumulated rotation phase of that ring. SpinnerDots derives its angle as
    // GetTime() * speed — an absolute function of wall time — so handing it a
    // different speed when the run state flips would teleport the ring. We
    // integrate the phase ourselves and back out the speed that reproduces it,
    // which keeps the rotation continuous across a pause/resume.
    float spinner_phase_ = 0.f;

    void renderRunButtons( GuiContext& ctx );
    void renderSimulationStats( GuiContext& ctx );
    void renderRetainedMemory( GuiContext& ctx );
    void renderOutput( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
