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
 * @brief "Control" window (docked top-left): run control and live solver statistics —
 * state, spinner, time, iterations, ms/iteration, ETA, pause/resume, stop, and the
 * memory the retained result panels hold.
 * @note The window ID string stays "Control##ctrl": users' imgui.ini dock layouts
 * reference it.
 */
class ControlWindow {
   public:
    /**
     * @brief Draws the run-control, progress, output and results cards.
     * The minimum window width keeps the two-column stat grid and the side-by-side
     * progress cards legible; below it they would crush.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    std::deque<float> dt_history_; ///< dt history for the mini-plot.
    static constexpr int kDtHistMax = 256; ///< capacity of dt_history_

    /**
     * @brief ETA / ms-per-iteration rolling-average state.
     */
    struct RateSample {
        double sim_t;      ///< simulation time at the sample
        double elapsed;    ///< wall time at the sample
        size_t iterations; ///< iteration count at the sample
    };
    std::deque<RateSample> rate_history_; ///< Rolling samples used for the ETA and ms-per-iteration readouts.
    static constexpr int kRateHistMax = 100; ///< capacity of rate_history_

    bool progress_open_ = true; ///< Open/closed state of the collapsible section cards.
    bool output_open_   = true; ///< Output card expanded?
    bool results_open_  = true; ///< Results card expanded?

    float spinner_nextdot_ = 0.f; ///< Animation phase for the ImSpinner dot ring at the head of the control row. @note SpinnerDots reads and wraps this float; the caller advances it each frame, briskly while the solver steps and slowly while paused, so the spinner idles instead of stopping.

    float spinner_phase_ = 0.f; ///< Accumulated rotation phase of that ring. SpinnerDots derives its angle from GetTime() * speed, so handing it a different speed on a run-state flip would teleport the ring. The phase is integrated here and the speed backed out of it, keeping rotation continuous across pause/resume.

    /**
     * @brief Draws the spinner, the state label and the resume/pause and stop buttons.
     * The spinner is always drawn, fast and white while the solver steps and slow and
     * amber while it is parked, so the row's geometry never changes with the run
     * state and nothing can shift. The row is positioned with explicit screen
     * coordinates rather than SameLine(), which would anchor the next block to the
     * spinner's shorter line box, and the vertical offset subtracts FramePadding
     * because SpinnerDots centres its ring on pos + (radius, radius + FramePadding.y).
     * The ring's phase is integrated here and the matching speed passed in, since
     * SpinnerDots derives its angle from wall time and a changed speed would jump the
     * ring on the next state flip. Stop only raises a request: the teardown freezes
     * panels, detaches the registry and destroys the solver, none of which may happen
     * mid-frame while other windows still render against those objects.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRunButtons( GuiContext& ctx );
    /**
     * @brief Draws the progress cards and the labelled rate grid.
     * ms/iteration and the ETA are taken from the first and last sample of the rolling
     * window, not from a per-frame difference.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderSimulationStats( GuiContext& ctx );
    /**
     * @brief Render the retained result-panel memory readout.
     * Result panels keep the raw values of the run they froze so their display mode
     * stays switchable after the solver is gone. That trade is why this readout
     * exists: the cost stays visible, and the tooltip names the way to release it.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRetainedMemory( GuiContext& ctx );
    /**
     * @brief Draws the output cadence rows and the FFT filter switch.
     * The global cadence is the default for every channel and is never tinted. There is
     * no override checkbox, so editing a channel's field arms its override (shown by
     * the accent frame) and right-click returns it to the global cadence. A channel
     * that inherits mirrors the global value into its staging slot so the field shows
     * the effective cadence and a drag starts from it; the solver reads effective(), so
     * that write is invisible. The manual save writes the shared device_data_full
     * staging buffer the solver thread also uses, hence the pause.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] save_clicked [bool] raised by the card's header action button ("Save matrices now").
     * @param[in] open [bool] False while the card body is collapsed; the save still runs.
     */
    void renderOutput( GuiContext& ctx, bool save_clicked, bool open );
};

}

#endif
