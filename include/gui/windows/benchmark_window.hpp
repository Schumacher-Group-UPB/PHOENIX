#pragma once

#ifdef SFML_RENDER

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "bench_kernels.hpp"
#include "misc/benchmark_export.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// "Benchmarking" window. Hosts BOTH kernel-timing modes, which measure different
// things and must not be confused for one another:
//
//   - RUNTIME benchmark (the "Live sampling" tab): per-kernel timings sampled
//     from the running simulation through the TimeIt instrumentation. Cheap to
//     watch, but the instrumentation costs ~+105% on CUDA against ~+12% on
//     Vulkan, so its absolute numbers are inflated and not comparable across
//     backends.
//   - ISOLATED kernel benchmark (the "Isolated" tab): the same measurement
//     `--benchmark kernels` performs, run on demand against the live solver with
//     the solver thread parked. Times batches rather than individual launches,
//     so it carries no observer overhead. This is the tab to trust for a
//     kernel's actual cost.
//
// The isolated tab calls straight into BenchKernels::measure — the same function
// the CLI mode uses — so the two can never drift into measuring different things.
class BenchmarkWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

    // Copy the process-global timing stores into this window, so the run's
    // numbers survive the run.
    //
    // TimeIt and KernelCostStore are process-global and NOT owned by the solver:
    // SimulationSession::initializeSolver() clears both, so a relaunch wipes
    // them. Anything not copied out while the stopping run's data is still there
    // is gone for good. Called by GuiApp::onSessionStopped().
    void captureStoppedTimings( GuiContext& ctx );

    // True once a stopped run's timings have been copied in. The window listing
    // (core/window_dispatch.cpp) needs this: without it the window would be
    // dropped from the table at exactly the moment its data was preserved, and
    // the capture above would be pointless.
    [[nodiscard]] bool hasStoppedTimings() const { return stopped_.valid; }

   private:
    // The captured copy. Used by the live-sampling tab in place of the global
    // stores whenever the session has no solver.
    struct StoppedTimings {
        bool                                       valid = false;
        std::map<std::string, std::vector<double>> times;   // TimeIt::snapshot()
        std::vector<BenchmarkExport::KernelStats>  stats;   // aggregated at capture time
        double                                     peak_gbs = 0.0;
        double                                     wall_s = 0.0;    // TimeIt::totalRuntime()
        size_t                                     memory_bytes = 0;
        size_t                                     iterations = 0;  // sys.iteration at capture
        int                                        warmup = 0;      // warmup the stats used
    };
    StoppedTimings stopped_;

    // ---- tabs ---- //
    void renderRuntimeTab( GuiContext& ctx );
    void renderIsolatedTab( GuiContext& ctx );

    // Whether the ACTIVE backend supports live instrumentation
    // (BackendCapabilities::supports_live_instrumentation). Vulkan cannot yet,
    // so on it the live-sampling tab is disabled behind an explanation rather
    // than reaching the throwing DispatcherVulkan::invalidate.
    [[nodiscard]] bool liveInstrumentationSupported( GuiContext& ctx ) const;

    // ---- isolated kernel benchmark ---- //
    BenchKernels::Results isolated_;
    bool isolated_has_results_ = false;
    std::string isolated_status_;
    // Wall time the last isolated measurement took, so the user can see what a
    // higher reps/batch is costing them before they raise it further.
    double isolated_elapsed_s_ = 0.0;
    std::string isolated_export_status_;

    enum class SortCol { Name, Percent, Mean, Min, Max, Std, CV, Calls, Total, Bytes, GBs, PctPeak, Delta };
    enum class DetailMode { Histogram, Trend };

    int  hist_window_   = 256;
    bool grouped_       = true;
    std::string selected_name_; // kernel whose detail (histogram/trend) is shown
    DetailMode detail_mode_ = DetailMode::Histogram;

    // Regression reference: name -> mean_us at capture time.
    std::map<std::string, double> reference_;
    // Achieved GB/s at the moment the reference was captured. Snapshotting this
    // alongside the times is what turns the existing baseline button into a
    // cross-BACKEND comparison: capture on CUDA, restart on Vulkan, and the
    // delta says whether the kernels got slower or only the submits did.
    std::map<std::string, double> reference_gbs_;
    bool has_reference_ = false;

    std::string export_status_; // result message of the last manual export
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
