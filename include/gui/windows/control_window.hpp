#pragma once

/**
 * @file control_window.hpp
 * @brief Run-state content of the Properties Run tab: progress, speed limit, statistics, processing channels and results.
 */

#ifdef SFML_RENDER

#include <deque>

#include "gui/core/property_spec.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Run-state rows (no window of its own): the state and progress readout, the speed limit, the live
 * statistics, the processing-channel table with its FFT filter and the memory the retained result panels
 * hold. The Properties window draws them as custom rows of its Run and Output tabs; the same table edits
 * the staged schedule before a launch and the live one while running, through the parameter editor.
 */
class ControlWindow {
   public:
    /**
     * @brief Draws one custom row.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] row [CustomRow] StateProgress, Speed, Statistics, ChannelTable, FftFilter, SaveMatrices, Results or ParamMode; other values draw nothing.
     */
    void renderCustom( GuiContext& ctx, CustomRow row );

    /**
     * @brief Samples the run-rate history once per frame (repeated calls in one frame are no-ops), so the status bar and the Run tab show the same numbers.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the clock and parameters.
     */
    void sample( GuiContext& ctx );

    /**
     * @brief Wall milliseconds per iteration over the rolling window, as of the last sample().
     * @return [double] Milliseconds, negative while unknown.
     */
    double msPerIteration() const { return rates_.ms_per_it; }

    /**
     * @brief Estimated wall seconds to t_max, as of the last sample().
     * @return [double] Seconds, negative while unknown.
     */
    double etaSeconds() const { return rates_.eta_s; }

   private:
    /**
     * @brief ETA / ms-per-iteration rolling-average state.
     */
    struct RateSample {
        double sim_t;      ///< simulation time at the sample
        double elapsed;    ///< wall time at the sample
        size_t iterations; ///< iteration count at the sample
    };
    std::deque<float> dt_history_;           ///< Recent timesteps for the sparkline.
    static constexpr int kDtHistMax = 256;   ///< capacity of dt_history_
    std::deque<RateSample> rate_history_; ///< Rolling samples used for the ETA and ms-per-iteration readouts.
    static constexpr int kRateHistMax = 100; ///< capacity of rate_history_

    /**
     * @brief Rolling-window rates derived from rate_history_; negative means not yet known.
     */
    struct Rates {
        double ms_per_it = -1.0; ///< Wall milliseconds per iteration.
        double eta_s     = -1.0; ///< Estimated wall seconds to t_max.
    };

    Rates rates_;                 ///< Rates of the last sample().
    int   sampled_frame_ = -1;    ///< ImGui frame count of the last sample().

    /**
     * @brief Records this frame's rate sample and derives the rolling rates.
     * ms/iteration and the ETA are taken from the first and last sample of the rolling
     * window, not from a per-frame difference.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the clock and parameters.
     * @return [Rates] ms per iteration and ETA, negative while fewer than two samples exist.
     */
    Rates computeRates( GuiContext& ctx );

    /**
     * @brief Draws the progress bar and the t / t_max, dt and state rows.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the simulation clock and run state.
     */
    void renderState( GuiContext& ctx );

    /**
     * @brief Draws the speed-limit slider (log scale from slow to Max, in simulated ps per wall second) with its reset, and the current rate.
     * The right end is Max: unthrottled, the default. Needs a running solver; disabled before a launch.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the session and the clock.
     */
    void renderSpeed( GuiContext& ctx );

    /**
     * @brief Draws the iteration count, step cost, throughput, frame rate and ETA rows.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the clock and frame rate.
     */
    void renderStatistics( GuiContext& ctx );

    /**
     * @brief Draws the Live / Staged choice of running-mode edits and the default baseline actions (Save as default, Revert to default).
     * @param[in,out] ctx [GuiContext&] GUI context supplying the parameter editor.
     */
    void renderParamMode( GuiContext& ctx );

    /**
     * @brief Draws the "Save matrices now" action: every output matrix is written once with a `_manual` suffix.
     * The write uses the shared device_data_full staging buffer the solver thread also uses, hence the pause.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderSaveMatrices( GuiContext& ctx );

    /**
     * @brief Draws the processing table: the global cadence and one row per channel.
     * The "Output" row is the global cadence, the default of every channel except
     * stability. Every edit is committed through the parameter editor, so it is written to the staged
     * configuration before a launch and applied live, recorded on the timeline, while running.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderChannels( GuiContext& ctx );

    /**
     * @brief Draws the FFT filter switch, its `once` flag and its interval as property rows.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderFftFilter( GuiContext& ctx );

    /**
     * @brief Draws the retained result-panel memory readout.
     * Result panels keep the raw values of the run they froze so their display mode
     * stays switchable after the solver is gone. That trade is why this readout
     * exists: the cost stays visible, and the tooltip names the way to release it.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRetainedMemory( GuiContext& ctx );
};

}

#endif
