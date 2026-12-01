#pragma once

/**
 * @file control_window.hpp
 * @brief "Control" window: run state, live solver statistics and the processing-channel table.
 */

#ifdef SFML_RENDER

#include <deque>

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Control" window (docked top-left): run state and progress on top, the live rates
 * below, then the processing channels (gui, points, cuts, stats, history, series, stability)
 * with their intervals and `at` times, the FFT filter, and the memory the retained result
 * panels hold.
 * @note The window ID string stays "Control##ctrl": users' imgui.ini dock layouts
 * reference it.
 */
class ControlWindow {
   public:
    /**
     * @brief Draws the run-control, progress, processing and results cards.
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

    /**
     * @brief Rolling-window rates derived from rate_history_; negative means not yet known.
     */
    struct Rates {
        double ms_per_it = -1.0; ///< Wall milliseconds per iteration.
        double eta_s     = -1.0; ///< Estimated wall seconds to t_max.
    };

    bool processing_open_ = true; ///< Processing card expanded?
    bool results_open_    = true; ///< Results card expanded?

    float spinner_nextdot_ = 0.f; ///< Animation phase for the ImSpinner dot ring at the head of the control row. @note SpinnerDots reads and wraps this float; the caller advances it each frame, briskly while the solver steps and slowly while paused, so the spinner idles instead of stopping.

    float spinner_phase_ = 0.f; ///< Accumulated rotation phase of that ring. SpinnerDots derives its angle from GetTime() * speed, so handing it a different speed on a run-state flip would teleport the ring. The phase is integrated here and the speed backed out of it, keeping rotation continuous across pause/resume.

    /**
     * @brief Draws the spinner, the state label and the pause/resume and stop buttons.
     * The spinner is always drawn, fast and white while the solver steps and slow and
     * amber while it is parked, so the row's geometry never changes with the run
     * state and nothing can shift. The row is positioned with explicit screen
     * coordinates rather than SameLine(), which would anchor the next block to the
     * spinner's shorter line box, and the vertical offset subtracts FramePadding
     * because SpinnerDots centres its ring on pos + (radius, radius + FramePadding.y).
     * The ring's phase is integrated here and the matching speed passed in, since
     * SpinnerDots derives its angle from wall time and a changed speed would jump the
     * ring on the next state flip. The "Space" shortcut hint is drawn only when it fits
     * beside the label, and the Pause button never overlaps the state text. Stop only raises a request: the teardown freezes
     * panels, detaches the registry and destroys the solver, none of which may happen
     * mid-frame while other windows still render against those objects.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRunButtons( GuiContext& ctx );

    /**
     * @brief Records this frame's dt and rate sample and derives the rolling rates.
     * ms/iteration and the ETA are taken from the first and last sample of the rolling
     * window, not from a per-frame difference.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the clock and parameters.
     * @return [Rates] ms per iteration and ETA, negative while fewer than two samples exist.
     */
    Rates sampleRates( GuiContext& ctx );

    /**
     * @brief Draws the progress bar card and the dt sparkline card side by side, then the labelled rate grid.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderProgress( GuiContext& ctx );

    /**
     * @brief Draws the progress card: percentage, `t / t_max` and the bar; the percentage is dropped when the card is too narrow for both.
     * @param[in] ctx [GuiContext&] GUI context supplying the simulation clock.
     * @param[in] height [float] Inner height of the card in pixels, shared with the dt card.
     */
    void renderProgressBar( GuiContext& ctx, float height );

    /**
     * @brief Draws the dt card: the current dt and its history sparkline, replaced by a dimmed "constant step" note while the history is flat.
     * @param[in] ctx [GuiContext&] GUI context supplying the current dt.
     * @param[in] height [float] Inner height of the card in pixels, shared with the progress card.
     */
    void renderDtPlot( GuiContext& ctx, float height );

    /**
     * @brief Draws the iteration, ms/it, ps/s, FPS, it/s and ETA grid in compact table rows.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the clock and frame rate.
     * @param[in] rates [const Rates&] Rolling rates from sampleRates().
     */
    void renderRateGrid( GuiContext& ctx, const Rates& rates );

    /**
     * @brief Render the retained result-panel memory readout.
     * Result panels keep the raw values of the run they froze so their display mode
     * stays switchable after the solver is gone. That trade is why this readout
     * exists: the cost stays visible, and the tooltip names the way to release it.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRetainedMemory( GuiContext& ctx );

    /**
     * @brief Draws the processing table: one row per channel plus the FFT filter.
     * The "Output" row is the global cadence, the default of every channel except
     * stability. Every edit is committed through the Parameters window's apply path,
     * so it takes effect live and lands on the timeline. The manual save writes the
     * shared device_data_full staging buffer the solver thread also uses, hence the pause.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] save_clicked [bool] raised by the card's header action button ("Save matrices now").
     * @param[in] open [bool] False while the card body is collapsed; the save still runs.
     */
    void renderProcessing( GuiContext& ctx, bool save_clicked, bool open );

    /**
     * @brief Draws the FFT filter switch, its interval and the `once` flag.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderFftFilter( GuiContext& ctx );
};

}

#endif
