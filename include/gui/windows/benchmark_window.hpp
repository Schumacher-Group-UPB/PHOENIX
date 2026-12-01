#pragma once

/**
 * @file benchmark_window.hpp
 * @brief "Benchmarking" window: runtime sampling and isolated kernel benchmarks.
 */

#ifdef SFML_RENDER

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "bench_kernels.hpp"
#include "misc/benchmark_export.hpp"
#include "gui/core/window_frame.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Benchmarking" window. Hosts BOTH kernel-timing modes, which measure
 * different things and must not be confused for one another:
 *
 *   - RUNTIME benchmark ("Live sampling" tab): per-kernel timings sampled from the
 *     running simulation through TimeIt. Cheap to watch, but the instrumentation
 *     inflates absolute numbers and they are not comparable across backends.
 *   - ISOLATED kernel benchmark ("Isolated" tab): the measurement
 *     `--benchmark kernels` performs, run on demand with the solver thread parked.
 *     It times batches rather than individual launches, so it carries no observer
 *     overhead. This is the tab to trust for a kernel's actual cost.
 * @note The isolated tab calls straight into BenchKernels::measure, the same function
 * the CLI mode uses, so the two can never drift into measuring different things.
 */
class BenchmarkWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the banner, the tab bar and the backend gate.
     * Live sampling instruments the running execution plan (timestamp nodes via
     * Dispatcher::invalidate) and runs the bandwidth probe, so a backend that does not
     * advertise BackendCapabilities::supports_live_instrumentation gets an explanation
     * instead of the tabs. The ImGui id stays "Benchmarking##bench" because users'
     * imgui.ini dock layouts reference it.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

    /**
     * @brief The window's tabs (label + body). Single source for rendering and
     *        for the screenshot candidate list.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @return [std::vector<TabPage>] Tab pages in display order.
     */
    std::vector<TabPage> tabs( GuiContext& ctx );

    /**
     * @brief Copy the process-global timing stores into this window, so the run's
     * numbers survive the run.
     * TimeIt and KernelCostStore are process-global and not owned by the run:
     * initializeSolver() clears both, so anything not copied while the stopping run's
     * data is still there is gone. The aggregate is frozen with the warmup configured
     * at stop and with no sample window, so the copy holds the whole run; it cannot be
     * re-aggregated later because aggregateKernels() reads the globals, not the copy.
     * An empty store leaves valid false, which keeps the ordinary "no timing data yet"
     * message instead of an empty frozen view.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver and parameters.
     * @note TimeIt and KernelCostStore are process-global, and
     * SimulationSession::initializeSolver() clears both, so a relaunch wipes them.
     * Called by GuiApp::onSessionStopped().
     */
    void captureStoppedTimings( GuiContext& ctx );

    /**
     * @brief True once a stopped run's timings have been copied in.
     * @return [bool] True when captureStoppedTimings() has run for the stopped run.
     * @note The window listing needs this: without it the window would be dropped from
     * the table exactly when its data was preserved.
     */
    [[nodiscard]] bool hasStoppedTimings() const { return stopped_.valid; }

   private:
    /**
     * @brief The captured copy. Used by the live-sampling tab in place of the global
     *        stores whenever the session has no solver.
     */
    struct StoppedTimings {
        bool                                       valid = false; ///< whether a capture exists
        std::map<std::string, std::vector<double>> times;   ///< TimeIt::snapshot()
        std::vector<BenchmarkExport::KernelStats>  stats;   ///< aggregated at capture time
        double                                     peak_gbs = 0.0;   ///< peak bandwidth
        double                                     wall_s = 0.0;     ///< TimeIt::totalRuntime()
        size_t                                     memory_bytes = 0; ///< tracked memory
        size_t                                     iterations = 0;   ///< sys.iteration at capture
        int                                        warmup = 0;       ///< warmup the stats used
    };
    StoppedTimings stopped_; ///< Timings and kernel statistics copied from the process-global stores when the run stopped.

    /**
     * @brief Draws the live-sampling controls, the kernel table and the detail plots.
     * The backend gate repeats the one render() applied, because a disabled widget is
     * only cosmetic: a keyboard path or a future refactor could still reach
     * dispatcher().invalidate() or measureBandwidthGBs(). TimeIt is process-global, so
     * with no solver the tab shows the copy taken at stop — a relaunch clears the
     * globals. Enabling sampling must re-record the plan, since the timestamp nodes
     * are baked in at record time and replaying an uninstrumented plan samples
     * nothing; that also stops paying for the nodes when it is switched off. If the
     * run did not start with `--benchmark` there is no device bandwidth yet, so it is
     * probed once here. The frozen aggregate is reported with the warmup configured at
     * stop, and kernels with no counted float work are left off the roofline because
     * they would sit at zero on a log-log plot.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRuntimeTab( GuiContext& ctx );
    /**
     * @brief Draws the isolated-benchmark protocol, the actions, the tables and the sweep plot.
     * The protocol fields are written without a solver pause: nothing on the solver's
     * step path reads `benchmark.kernels`, and only BenchKernels::measure consumes
     * them, with the solver parked. The measurement drives the dispatcher directly —
     * recording plans, submitting batches, tearing them down — so the pause covers the
     * whole call. The wall clock used to sanity-check the totals follows the same
     * frozen-copy rule as the live tab, since TimeIt is global.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderIsolatedTab( GuiContext& ctx );

    struct RuntimeData;

    /**
     * @brief Draws the sampling parameters popover: record window, readback rate, statistics window and memory.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the benchmark settings and solver pause.
     * @param[in] all_times [const std::map<std::string, std::vector<double>>&] Raw samples, which bound the statistics window.
     */
    void renderSamplingSettings( GuiContext& ctx, const std::map<std::string, std::vector<double>>& all_times );

    /**
     * @brief Draws the export popover: the JSON/CSV export button and its kernel filter.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the benchmark settings.
     */
    void renderSamplingExport( GuiContext& ctx );

    /**
     * @brief Draws the Record switch with its state sentence.
     * Switching it re-records the execution plan (the timestamp nodes are baked in at record time) and probes
     * the device bandwidth once when the run did not start with `--benchmark`.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver and benchmark settings.
     */
    void renderSamplingToggle( GuiContext& ctx );

    /**
     * @brief Collects the timings, statistics and table rows of the live (or stopped) run.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver and benchmark settings.
     * @param[out] d [RuntimeData&] Receives the data.
     * @return [bool] False when there is no timing data yet.
     */
    [[nodiscard]] bool collectRuntimeData( GuiContext& ctx, RuntimeData& d ) const;

    /**
     * @brief Draws the step-time line and the memory-traffic line.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the benchmark settings.
     * @param[in] d [const RuntimeData&] Data to summarise.
     */
    void renderRuntimeSummary( GuiContext& ctx, const RuntimeData& d ) const;

    /**
     * @brief Draws the reference controls (set or clear the baseline) and the stage grouping switch.
     * @param[in] d [RuntimeData&] Data whose means become the reference.
     */
    void renderReferenceRow( RuntimeData& d );

    /**
     * @brief Draws the sortable kernel table with a fitted kernel-name column and a frozen header row.
     * @param[in,out] d [RuntimeData&] Data; its rows are sorted in place.
     * @param[in] height [float] Outer height of the table in pixels.
     */
    void renderKernelTable( RuntimeData& d, float height );

    /**
     * @brief Draws the histogram or trend of the selected kernel.
     * The plot fills the remaining height, leaving room for the Roofline header when one follows.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the benchmark settings.
     * @param[in] d [const RuntimeData&] Data holding the raw samples.
     */
    void renderKernelDetail( GuiContext& ctx, const RuntimeData& d );

    /**
     * @brief Draws the roofline plot of the kernels that report floating-point work.
     * @param[in] d [const RuntimeData&] Data supplying the kernels and the device bandwidth.
     */
    void renderRoofline( const RuntimeData& d ) const;

    /**
     * @brief Draws the isolated-benchmark protocol popover.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the benchmark settings.
     */
    void renderIsolatedProtocol( GuiContext& ctx );

    /**
     * @brief Measures every kernel of the running solver on its own, with the solver paused.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver.
     */
    void runIsolated( GuiContext& ctx );

    /**
     * @brief Asks for a folder and writes the isolated report there.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the system.
     */
    void exportIsolated( GuiContext& ctx );

    /**
     * @brief Draws the per-step totals and the comparison with the run's real step time.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the system.
     */
    void renderIsolatedSummary( GuiContext& ctx );

    /**
     * @brief Draws the summation cost against the summation order.
     * @param[in] ctx [GuiContext&] GUI context supplying the iterator name.
     */
    void renderSweepPlot( GuiContext& ctx ) const;

    /**
     * @brief Whether the active backend supports live instrumentation
     * (BackendCapabilities::supports_live_instrumentation).
     * The lookup goes through the registry, which keeps the deliberately narrow
     * Dispatcher seam untouched.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the active backend.
     * @return [bool] The capability flag; an unknown backend name falls back to true so a
     *         misconfigured name never wrongly disables the window.
     * @note Vulkan does not, so there the live-sampling tab is disabled behind an
     * explanation rather than reaching the throwing DispatcherVulkan::invalidate.
     */
    [[nodiscard]] bool liveInstrumentationSupported( GuiContext& ctx ) const;

    BenchKernels::Results isolated_; ///< Isolated kernel benchmark state.
    bool isolated_has_results_ = false; ///< whether isolated_ holds results
    std::string isolated_status_;       ///< isolated benchmark status line
    double isolated_elapsed_s_ = 0.0; ///< Wall time the last isolated measurement took, so the user can see what a higher reps/batch is costing them before they raise it further.
    std::string isolated_export_status_; ///< result message of the last isolated export

    /**
     * @brief Sortable columns of the results table.
     */
    enum class SortCol {
        Name,    ///< kernel name.
        Percent, ///< share of total time.
        Mean,    ///< mean time per call.
        Min,     ///< minimum time.
        Max,     ///< maximum time.
        Std,     ///< standard deviation.
        CV,      ///< coefficient of variation.
        Calls,   ///< call count.
        Total,   ///< total time.
        Bytes,   ///< bytes touched.
        GBs,     ///< achieved bandwidth.
        PctPeak, ///< percent of peak bandwidth.
        Delta,   ///< change against the reference.
    };
    /**
     * @brief Detail view shown for the selected kernel.
     */
    enum class DetailMode {
        Histogram, ///< time histogram.
        Trend,     ///< time trend over the run.
    };

    int  hist_window_   = 256;  ///< histogram window size
    bool grouped_       = true; ///< group the rows by kernel family
    std::string selected_name_; ///< kernel whose detail (histogram/trend) is shown
    DetailMode detail_mode_ = DetailMode::Histogram; ///< selected detail view

    std::map<std::string, double> reference_; ///< Regression reference: name -> mean_us at capture time.
    std::map<std::string, double> reference_gbs_; ///< Achieved GB/s when the reference was captured. @note Snapshotting this alongside the times makes the baseline button a cross-backend comparison: capture on CUDA, restart on Vulkan, and the delta says whether the kernels got slower or only the submits did.
    bool has_reference_ = false; ///< whether a regression reference was captured

    std::string export_status_; ///< result message of the last manual export
};

}

#endif
