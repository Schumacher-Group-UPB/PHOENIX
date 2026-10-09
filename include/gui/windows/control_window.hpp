#pragma once

/**
 * @file control_window.hpp
 * @brief "Control" window: run control and live solver statistics.
 */

#ifdef SFML_RENDER

#include <deque>

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Control" window (docked top-left): RUN CONTROL ONLY — what the solver
 *        is doing right now (state, spinner, time, iterations, ms/iteration,
 *        ETA), pause/resume, stop, and the memory the retained result panels
 *        hold.
 *
 * The window ID string stays "Control##ctrl" — users' imgui.ini dock layouts
 * reference it.
 */
class ControlWindow {
   public:
    /** @brief Render the Control window body. */
    void render( GuiContext& ctx );

   private:
    /** @brief dt history for the mini-plot. */
    std::deque<float> dt_history_;
    static constexpr int kDtHistMax = 256; ///< capacity of dt_history_

    /** @brief ETA / ms-per-iteration rolling-average state. */
    struct RateSample {
        double sim_t;      ///< simulation time at the sample
        double elapsed;    ///< wall time at the sample
        size_t iterations; ///< iteration count at the sample
    };
    std::deque<RateSample> rate_history_;
    static constexpr int kRateHistMax = 100; ///< capacity of rate_history_

    /** @brief Open/closed state of the collapsible section cards. */
    bool progress_open_ = true; ///< Progress card expanded?
    bool output_open_   = true; ///< Output card expanded?
    bool results_open_  = true; ///< Results card expanded?

    /**
     * @brief Animation phase for the ImSpinner dot ring at the head of the control row.
     *        ImSpinner's SpinnerDots takes a float* it reads and wraps (negative -> dots);
     *        the caller advances it every frame — briskly while the solver steps, slowly
     *        while it is paused, so the spinner idles instead of stopping.
     */
    float spinner_nextdot_ = 0.f;

    /**
     * @brief Accumulated rotation phase of that ring. SpinnerDots derives its angle as
     *        GetTime() * speed — an absolute function of wall time — so handing it a
     *        different speed when the run state flips would teleport the ring. We
     *        integrate the phase ourselves and back out the speed that reproduces it,
     *        which keeps the rotation continuous across a pause/resume.
     */
    float spinner_phase_ = 0.f;

    /** @brief Render the run control buttons (pause / resume / stop). */
    void renderRunButtons( GuiContext& ctx );
    /** @brief Render the live simulation statistics. */
    void renderSimulationStats( GuiContext& ctx );
    /** @brief Render the retained result-panel memory readout. */
    void renderRetainedMemory( GuiContext& ctx );
    /**
     * @brief Render the Output card body. @p save_clicked is raised by the card's
     * header action button ("Save matrices now"); @p open is the section's state.
     */
    void renderOutput( GuiContext& ctx, bool save_clicked, bool open );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
