#ifdef SFML_RENDER

#include "gui/windows/benchmark_window.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include "imgui.h"
#include "implot.h"
#include "nfd.h"
#include "bench_kernels.hpp"
#include "backend/bandwidth_probe.hpp"
#include "backend/backend.hpp"
#include "misc/benchmark_export.hpp"
#include "misc/kernel_cost.hpp"
#include "misc/timeit.hpp"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

namespace {

// Group label for a kernel name (used by the grouping view). One enum +
// single lookup table so groupOf/groupRank can never disagree on names.
enum class Group { RkStages, RkSums, Fft, Sync, Rng, Other };

constexpr const char* kGroupNames[] = {
    "RK stages", "RK sums", "FFT", "Sync", "RNG", "Other",
};

Group groupOf( const std::string& name ) {
    if ( name.rfind( "Sum for K", 0 ) == 0 || name == "Sum for Error" ) return Group::RkSums;
    if ( name.size() >= 2 && name[0] == 'K' && std::isdigit( (unsigned char)name[1] ) ) return Group::RkStages;
    if ( name.rfind( "FFT", 0 ) == 0 ) return Group::Fft;
    if ( name.rfind( "Synchronization", 0 ) == 0 ) return Group::Sync;
    if ( name.rfind( "random_number", 0 ) == 0 ) return Group::Rng;
    return Group::Other;
}

const char* groupName( Group g ) { return kGroupNames[(int)g]; }

// Fixed group display order (RK first, other last).
int groupRank( Group g ) { return (int)g; }

struct Row {
    std::string name;
    Group       group = Group::Other;
    double percent = 0.0;
    double mean_us = 0.0, min_us = 0.0, max_us = 0.0, std_us = 0.0, cv = 0.0;
    long long calls = 0;
    double total_us = 0.0;
    bool   has_delta = false;
    double delta_pct = 0.0;
    // cost model
    unsigned long long bytes = 0;
    double gbs = 0.0;      // achieved bandwidth
    double pct_peak = 0.0; // vs the measured device bandwidth, 0 = unknown
    double intensity = 0.0;
    bool   has_gbs_delta = false;
    double gbs_delta_pct = 0.0;
};

} // namespace

void BenchmarkWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 860, 660 ), ImGuiCond_FirstUseEver );
    // Users' imgui.ini dock layouts reference this window ID, so it stays
    // "Benchmarking##bench" whatever the contents.
    if ( !beginWindow( ctx, "Benchmarking##bench", &open ) ) {
        endWindow();
        return;
    }

    // Live sampling instruments the running execution plan (timestamp nodes via
    // Dispatcher::invalidate) and runs the bandwidth probe. The active backend
    // must advertise both (BackendCapabilities::supports_live_instrumentation);
    // gate the whole body off with an explanation rather than reach it on a
    // backend that cannot.
    const bool live_ok = liveInstrumentationSupported( ctx );
    if ( !live_ok ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::warning() ); // warning
        ImGui::TextWrapped( "Live benchmarking is not available on the '%s' backend. Run\n"
                            "'PHOENIX --benchmark kernels ...' headless instead, which works on every backend.",
                            ctx.system().backend.c_str() );
        ImGui::PopStyleColor();
        attachTooltip( "Live benchmarking = instrumenting the running execution plan with timestamp nodes\n"
                       "(Dispatcher::invalidate) plus the bandwidth probe. The headless '--benchmark kernels'\n"
                       "mode does NOT depend on this capability and works on every backend." );
        ImGui::Separator();
    }

    // Disabled window = nothing clickable. The guard below (not the disabled UI)
    // is what actually keeps dispatcher().invalidate() / measureBandwidthGBs()
    // from being reached — a disabled widget cannot be clicked, but a keyboard or
    // a future refactor still could.
    {
        ScopedDisabled lock( !live_ok );
        tabBar( ctx, "##bench_tabs", tabs( ctx ) );
    }

    endWindow();
}

std::vector<TabPage> BenchmarkWindow::tabs( GuiContext& ctx ) {
    (void)ctx;
    return {
        { "Live sampling",    [this]( GuiContext& c ) { renderRuntimeTab( c ); } },
        { "Isolated kernels", [this]( GuiContext& c ) { renderIsolatedTab( c ); } },
    };
}

bool BenchmarkWindow::liveInstrumentationSupported( GuiContext& ctx ) const {
    const auto& sys = ctx.system();
    // Registry lookup, so the deliberately-narrow Dispatcher seam is untouched.
    // An unknown/disabled backend name falls back to supported, so a
    // misconfigured name never wrongly disables the window.
    const PHOENIX::BackendCapabilities* caps = PHOENIX::BackendRegistry::find( sys.backend );
    return caps ? caps->supports_live_instrumentation : true;
}

void BenchmarkWindow::captureStoppedTimings( GuiContext& ctx ) {
    const auto& sys = ctx.system();

    // Everything here is read out of PROCESS-GLOBAL stores that outlive no run:
    // SimulationSession::initializeSolver() calls TimeIt::clear() and
    // KernelCostStore::clear(), so the moment a next run is launched these
    // numbers are gone. Copying them into the window is the only thing that
    // makes the finished run's timings survive it.
    stopped_.times = PHOENIX::TimeIt::snapshot();

    // The aggregate is frozen with the warmup that was configured at stop and
    // with NO sample window, so the copy holds the whole run rather than
    // whatever the slider happened to show. Re-aggregating later is impossible:
    // aggregateKernels() reads the globals, not this copy.
    PHOENIX::BenchmarkExport::AggregateOptions opts;
    opts.warmup = sys.benchmark.warmup;
    stopped_.stats = PHOENIX::BenchmarkExport::aggregateKernels( opts );

    stopped_.peak_gbs     = PHOENIX::KernelCostStore::peakBandwidthGBs();
    stopped_.wall_s       = PHOENIX::TimeIt::wallElapsed() > 0.0 ? PHOENIX::TimeIt::wallElapsed()
                                                                 : PHOENIX::TimeIt::totalRuntime();
    stopped_.memory_bytes = PHOENIX::TimeIt::memoryBytes();
    // Steady-window iterations only: the first output step is preparation.
    const size_t total_iters = (size_t)sys.iteration;
    const size_t start_iter  = PHOENIX::TimeIt::wallStartIter();
    stopped_.iterations   = total_iters > start_iter ? total_iters - start_iter : total_iters;
    stopped_.warmup       = sys.benchmark.warmup;

    // An empty store means the run never recorded anything; keeping valid=false
    // then leaves the tab showing its ordinary "no timing data yet" message
    // instead of an empty frozen view.
    stopped_.valid = !stopped_.times.empty();
}

void BenchmarkWindow::renderRuntimeTab( GuiContext& ctx ) {
    // The live-sampling path instruments the execution plan and runs the
    // bandwidth probe; the active backend must support that. When it does not,
    // render() already printed the banner and disabled the whole window — this
    // guard is the actual fix, so a path the disabled UI does not cover (a
    // keyboard shortcut, a future refactor) still cannot reach
    // dispatcher().invalidate() / measureBandwidthGBs().
    if ( !liveInstrumentationSupported( ctx ) ) return;

    auto& sys = ctx.system();

    // Live sampling reads the process-global instrumentation store. That store
    // belongs to the PROCESS, not to the run, so once this session has no solver
    // we show the copy taken at stop instead — otherwise a relaunch (which
    // clears the globals) would blank out the finished run's numbers.
    const bool live        = ctx.hasSolver();
    const bool frozen_view = !live && stopped_.valid;
    // Named local, not a temporary: `all_times` binds a reference to it.
    const std::map<std::string, std::vector<double>> live_times =
        live ? PHOENIX::TimeIt::snapshot() : std::map<std::string, std::vector<double>>{};
    const auto& all_times = frozen_view ? stopped_.times : live_times;

    if ( frozen_view ) {
        ImGui::TextColored( Theme::warning(),
                            "Stopped run — frozen timings (%zu iterations, %.2f s wall).",
                            stopped_.iterations, stopped_.wall_s );
        attachTooltip( "The run has ended. These are the timings copied out of the global\n"
                       "instrumentation store when it stopped; the sample window below still\n"
                       "slices the per-kernel detail plot, but the table is fixed at the\n"
                       "aggregate taken at that moment." );
    }

    // What this tab is, and what it is not. The distinction matters enough to
    // spend a line on: these timings come from instrumenting a LIVE simulation,
    // which costs enough on CUDA (~+105%, event nodes inside the captured graph;
    // ~+12% on Vulkan) that the absolute numbers are inflated and not comparable
    // between backends. Useful for watching a running simulation and for ranking
    // kernels within one backend — not for quoting a kernel's cost.
    ImGui::TextDisabled( "Live sampling of the running simulation — includes measurement overhead." );
    if ( ImGui::IsItemHovered() )
        ImGui::SetTooltip( "Timings are sampled from the running simulation, so they include the cost of\n"
                           "measuring them (~+105%% on CUDA, ~+12%% on Vulkan). Good for a live readout\n"
                           "and for comparing kernels within one backend.\n\n"
                           "For a kernel's actual cost, and for comparing CUDA against Vulkan, use the\n"
                           "'Isolated kernels' tab." );

    bool& bench_on = sys.benchmark.enabled;

    // --- group bodies -------------------------------------------------------
    auto body_sampling = [&]() {
        // Live sampling instruments the running execution plan, so the toggle only
        // has an effect with a solver.
        {
            ScopedDisabled lock( !ctx.hasSolver() );
            if ( labeledSwitch( "Enable", bench_on, "##bench_toggle" ) && ctx.hasSolver() ) {
            // The solver thread reads sys.benchmark.* every step — park it around
            // the write; clear() is itself mutex-guarded.
            ScopedSolverPause pause( ctx.solver_ctl );
            PHOENIX::TimeIt::clear(); // flush stale data on toggle

            // Force the execution plan to be re-recorded, or this checkbox does
            // nothing on a run that did not start with --benchmark.
            //
            // The per-kernel timestamps are recorded INTO the plan (graph event
            // nodes on CUDA, query writes on Vulkan) at the moment it is recorded.
            // A plan captured while benchmarking was off contains no timestamp
            // nodes, and replaying it forever after produces no samples however
            // this flag is set. Re-recording is what actually turns sampling on and
            // off — and switching it off matters just as much, since it is what
            // stops paying for the nodes.
            ctx.solver().dispatcher().invalidate();

            // The device bandwidth is probed at startup only when the run began
            // with --benchmark, so a run that enables it here has none and every
            // "% peak" would read "-". Probe it now, once.
            if ( bench_on && PHOENIX::KernelCostStore::peakBandwidthGBs() <= 0.0 ) {
                const double gbs = sys.benchmark.peak_gbs > 0.0
                                       ? sys.benchmark.peak_gbs
                                       : PHOENIX::measureBandwidthGBs( ctx.solver().dispatcher(), sys.precision, sys.block_size );
                PHOENIX::KernelCostStore::setPeakBandwidthGBs( gbs );
            }
        }
        }
        ImGui::SameLine();
        {
            const bool cache_full = bench_on && !sys.benchmarkingActive() &&
                                    PHOENIX::TimeIt::memoryBytes() >= sys.benchmark.maxSpaceBytes();
            ImGui::TextDisabled( !live                    ? "run stopped  (no recording)"
                                : sys.benchmarkingActive() ? "recording  (one sync/step)"
                                : cache_full            ? "cache full — recording stopped"
                                : bench_on              ? "outside record window"
                                                        : "off  (no overhead)" );
        }

        // Record window (same backend config the CLI parses).
        double w_from = (double)sys.benchmark.from, w_to = (double)sys.benchmark.to;
        if ( inlineDouble( "Record window [ps]", "##bench_from", &w_from, 90.f, "%.3g" ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            sys.benchmark.from = (PHOENIX::Type::real)w_from;
        }
        ImGui::SameLine();
        if ( inlineDouble( "to", "##bench_to", &w_to, 90.f, "%.3g" ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            sys.benchmark.to = (PHOENIX::Type::real)w_to;
        }
        ImGui::SameLine();
        ImGui::TextDisabled( "0 = t_end" );
        attachTooltip( "Only records timing between these simulation times (in ps).\nChanging this affects future recording only." );

        // Sampling controls (the rest of BenchmarkConfig, which the CLI exposes as
        // --benchmark warmup/iter/every/peak).
        {
            int warmup = sys.benchmark.warmup;
            if ( inlineInt( "Warmup:", "##bench_warmup", &warmup, 0, std::numeric_limits<int>::max(), 70.f ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                sys.benchmark.warmup = std::max( 0, warmup );
            }
            attachTooltip( "Samples discarded from the FRONT of each kernel's series before statistics.\n"
                           "The first launches of a kernel pay module/pipeline load and run at\n"
                           "pre-boost clocks, so including them biases the mean upward." );

            ImGui::SameLine();
            int iter = sys.benchmark.iter;
            if ( inlineInt( "Stop after:", "##bench_iter", &iter, 0, std::numeric_limits<int>::max(), 70.f ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                sys.benchmark.iter = std::max( 0, iter );
            }
            attachTooltip( "Stop recording after this many steps (0 = unlimited).\n"
                           "Caps the cost of leaving benchmarking on for a long run." );

            ImGui::SameLine();
            int every = sys.benchmark.every;
            if ( inlineInt( "Read back every:", "##bench_every", &every, 1, std::numeric_limits<int>::max(), 70.f ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                sys.benchmark.every = std::max( 1, every );
            }
            attachTooltip( "Steps between timestamp readbacks; this is also the sampling rate.\n"
                           "Each readback costs one device synchronization, which is most of what\n"
                           "makes live sampling expensive — raising it trades sample count (never\n"
                           "scarce) for overhead. Default 10." );

            ImGui::SameLine();
            double peak = sys.benchmark.peak_gbs;
            if ( inlineDouble( "Peak GB/s:", "##bench_peak", &peak, 80.f, "%.0f" ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                sys.benchmark.peak_gbs = std::max( 0.0, peak );
            }
            attachTooltip( "Device bandwidth the %peak column is measured against.\n"
                           "0 = the figure probed at startup with a STREAM-style copy (the honest\n"
                           "default). Set it to score against a datasheet number instead.\n"
                           "NOTE: changing this here does not re-probe; it only changes the yardstick." );
        }

        ImGui::SameLine();
        double max_mb = sys.benchmark.maxSpaceBytes() / ( 1024.0 * 1024.0 );
        if ( inlineDouble( "Max cache [MB]:", "##bench_max_space", &max_mb, 90.f, "%.0f" ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            sys.benchmark.max_space = max_mb > 0.0 ? (size_t)( max_mb * 1024.0 * 1024.0 ) : 0; // 0 -> default 1 GB
        }
        attachTooltip( "Total in-memory budget for all benchmark samples (the cache cap).\n"
                       "Recording stops once this is reached — min(with the record window)." );

        ImGui::SameLine();
        ImGui::Text( "Sample window:" );
        ImGui::SameLine();
        {
            int slider_max = 512;
            for ( const auto& [key, vec] : all_times )
                slider_max = std::max( slider_max, (int)vec.size() );
            hist_window_ = std::clamp( hist_window_, 10, slider_max );
            char wlabel[32];
            std::snprintf( wlabel, sizeof( wlabel ), "%d", hist_window_ );
            ImGui::SetNextItemWidth( 160.f );
            ImGui::SliderInt( "##bench_hw", &hist_window_, 10, slider_max, wlabel );
            attachTooltip( "Number of recent samples used for statistics" );
        }
    };

    auto body_export = [&]() {
        if ( ghostButton( "Export JSON+CSV..." ) ) {
            nfdchar_t* out = nullptr;
            if ( NFD_PickFolder( &out, nullptr ) == NFD_OKAY ) {
                const auto run_id = PHOENIX::BenchmarkExport::exportRun( ctx.system(), out );
                export_status_ = run_id.empty()
                                     ? "ERROR: benchmark export failed"
                                     : std::string( "Exported benchmark_" ) + run_id + ".json/.csv/_series.csv to " + out;
                NFD_FreePath( out );
            }
        }
        if ( !export_status_.empty() ) {
            ImGui::SameLine();
            ImGui::TextDisabled( "%s", export_status_.c_str() );
        }

        ImGui::Text( "Export filter:" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 130.f );
        char filt_buf[128];
        std::strncpy( filt_buf, sys.benchmark.filter.c_str(), sizeof( filt_buf ) - 1 );
        filt_buf[sizeof( filt_buf ) - 1] = '\0';
        if ( ImGui::InputText( "##bench_filter", filt_buf, sizeof( filt_buf ) ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            sys.benchmark.filter = filt_buf;
        }
        attachTooltip( "Glob ('*'/'?') applied to the JSON/CSV/series export only.\nThe table below always shows every kernel." );
    };

    ImGui::SeparatorText( "Sampling" );
    body_sampling();

    ImGui::SeparatorText( "Export" );
    body_export();

    ImGui::Separator();

    if ( all_times.empty() ) {
        ImGui::TextDisabled( "No timing data yet — enable sampling above and let the simulation run." );
        return;
    }

    // aggregateKernels() reads the global store, so it can only be re-run while
    // a run owns it. The frozen view serves the aggregate captured at stop.
    std::vector<PHOENIX::BenchmarkExport::KernelStats> stats;
    if ( frozen_view ) {
        stats = stopped_.stats;
    } else {
        PHOENIX::BenchmarkExport::AggregateOptions opts;
        opts.warmup      = sys.benchmark.warmup;
        opts.max_samples = hist_window_;
        stats = PHOENIX::BenchmarkExport::aggregateKernels( opts ); // unfiltered for display
    }

    if ( stats.empty() ) {
        ImGui::TextDisabled( "No kernel timing data yet." );
        return;
    }

    double total_mean = 0.0;
    for ( const auto& s : stats ) total_mean += s.mean_us;

    // The measured device bandwidth and the whole-step roofline, from the same
    // aggregate the table shows — so the header and the rows can never disagree.
    // Each of these three is a global read, so each has a frozen counterpart.
    const double peak_gbs = frozen_view ? stopped_.peak_gbs : PHOENIX::KernelCostStore::peakBandwidthGBs();
    // Same definition the control window shows, so the two panels agree: the
    // steady-state wall window (the first output step's preparation is excluded).
    const double live_wall = PHOENIX::TimeIt::wallElapsed() > 0.0 ? PHOENIX::TimeIt::wallElapsed()
                                                                 : PHOENIX::TimeIt::totalRuntime();
    const double wall_s   = frozen_view ? stopped_.wall_s : live_wall;
    const size_t total_it = (size_t)sys.iteration;
    const size_t start_it = PHOENIX::TimeIt::wallStartIter();
    const size_t iters    = frozen_view ? stopped_.iterations : ( total_it > start_it ? total_it - start_it : total_it );
    const double run_it_s = wall_s > 0.0 ? double( iters ) / wall_s : 0.0;
    const auto roofline = PHOENIX::BenchmarkExport::computeRoofline( stats, run_it_s );

    std::vector<Row> rows;
    rows.reserve( stats.size() );
    for ( const auto& s : stats ) {
        Row r;
        r.name     = s.name;
        r.group    = groupOf( s.name );
        r.percent  = total_mean > 0.0 ? s.mean_us / total_mean * 100.0 : 0.0;
        r.mean_us  = s.mean_us;
        r.min_us   = s.min_us;
        r.max_us   = s.max_us;
        r.std_us   = s.std_us;
        r.cv       = s.mean_us > 0.0 ? s.std_us / s.mean_us * 100.0 : 0.0;
        r.calls    = s.calls;
        r.total_us = s.total_us;
        r.bytes    = s.bytes();
        r.gbs      = s.achievedGBs();
        r.intensity = s.intensity();
        r.pct_peak = peak_gbs > 0.0 ? r.gbs / peak_gbs * 100.0 : 0.0;
        if ( const auto it = reference_gbs_.find( s.name ); it != reference_gbs_.end() && it->second > 0.0 ) {
            r.has_gbs_delta = true;
            r.gbs_delta_pct = ( r.gbs - it->second ) / it->second * 100.0;
        }
        auto it = reference_.find( s.name );
        if ( has_reference_ && it != reference_.end() && it->second > 0.0 ) {
            r.has_delta = true;
            r.delta_pct = ( s.mean_us - it->second ) / it->second * 100.0;
        }
        rows.push_back( std::move( r ) );
    }

    {
        double cur_step = 0.0;
        for ( const auto& [key, vec] : all_times ) {
            if ( key == "Main-Loop" || vec.empty() ) continue;
            cur_step += vec.back() * 1e6;
        }
        long long calls_total = 0;
        for ( const auto& s : stats ) calls_total += s.calls;

        char kpi[384];
        int len = std::snprintf( kpi, sizeof( kpi ),
                                 "avg per step: %.1f us   current: %.1f us   cumulative wall: %.2f s   samples: %lld   [units: us]",
                                 total_mean, cur_step, wall_s, calls_total );
        // The frozen aggregate was built with the warmup configured AT STOP, so
        // that is the number to report — the live field may have been edited since.
        const int shown_warmup = frozen_view ? stopped_.warmup : sys.benchmark.warmup;
        if ( shown_warmup > 0 )
            std::snprintf( kpi + len, sizeof( kpi ) - len, "   (warmup %d skipped)", shown_warmup );
        ImGui::TextUnformatted( kpi );

        if ( roofline.bytes_per_step > 0 ) {
            char rl[384];
            if ( roofline.peak_gbs > 0.0 ) {
                std::snprintf( rl, sizeof( rl ),
                               "traffic: %.1f MB/step   device: %.0f GB/s   ideal: %.0f it/s   actual: %.0f it/s   (%.0f%% of ideal)",
                               double( roofline.bytes_per_step ) / ( 1024.0 * 1024.0 ), roofline.peak_gbs,
                               roofline.theoretical_it_s, roofline.measured_it_s, roofline.efficiency * 100.0 );
            } else {
                std::snprintf( rl, sizeof( rl ),
                               "traffic: %.1f MB/step   actual: %.0f it/s   (device bandwidth not measured - run with --benchmark)",
                               double( roofline.bytes_per_step ) / ( 1024.0 * 1024.0 ), roofline.measured_it_s );
            }
            ImGui::TextUnformatted( rl );
            attachTooltip( "Traffic is COMPULSORY: one pass over each bound buffer.\n"
                           "Real DRAM traffic can exceed it (cache misses on the halo stencil) or\n"
                           "undercut it (L2 reuse), so 'ideal' is an upper bound on speed and the\n"
                           "percentage is the fraction of that ideal reached - not a hardware\n"
                           "utilisation figure." );
        }

        // Cache budget: how much of the max-space cap is used.
        const double used_mb = ( frozen_view ? (double)stopped_.memory_bytes
                                             : (double)PHOENIX::TimeIt::memoryBytes() ) / ( 1024.0 * 1024.0 );
        const double max_mb  = sys.benchmark.maxSpaceBytes() / ( 1024.0 * 1024.0 );
        char cache[128];
        std::snprintf( cache, sizeof( cache ), "benchmark cache: %.1f MB / %.1f MB", used_mb, max_mb );
        ImGui::TextDisabled( "%s", cache );
    }

    auto body_reference = [&]() {
        if ( !has_reference_ ) {
            if ( accentButton( "Set reference##bench_ref" ) ) {
                reference_.clear();
                for ( const auto& s : stats ) {
                    reference_[s.name] = s.mean_us;
                    reference_gbs_[s.name] = s.achievedGBs();
                }
                has_reference_ = true;
            }
            attachTooltip( "Captures the current per-kernel means; the table then shows a delta vs. this baseline." );
        } else {
            ImGui::TextColored( Theme::success(), "Reference set" );
            ImGui::SameLine();
            if ( ghostButton( "Clear reference##bench_ref" ) ) {
                reference_.clear();
                has_reference_ = false;
            }
        }
        ImGui::SameLine();
        (void)labeledSwitch( "Group by stage", grouped_, "##bench_group" );
    };
    ImGui::SeparatorText( "Reference" );
    body_reference();

    ImGui::Separator();

    // Kernel table, sortable via its own header row above the data.
    const int ncols = has_reference_ ? 13 : 12;
    if ( ImGui::BeginTable( "##bench_table", ncols,
                            ImGuiTableFlags_Sortable | ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_ScrollY,
                            ImVec2( 0.f, 0.f ) ) ) {
        ImGui::TableSetupColumn( "kernel", ImGuiTableColumnFlags_WidthStretch, 0.0f, (ImGuiID)SortCol::Name );
        ImGui::TableSetupColumn( "share", ImGuiTableColumnFlags_WidthFixed | ImGuiTableColumnFlags_DefaultSort, 115.f, (ImGuiID)SortCol::Percent );
        ImGui::TableSetupColumn( "mean", ImGuiTableColumnFlags_WidthFixed, 70.f, (ImGuiID)SortCol::Mean );
        ImGui::TableSetupColumn( "min", ImGuiTableColumnFlags_WidthFixed, 70.f, (ImGuiID)SortCol::Min );
        ImGui::TableSetupColumn( "max", ImGuiTableColumnFlags_WidthFixed, 70.f, (ImGuiID)SortCol::Max );
        ImGui::TableSetupColumn( "std", ImGuiTableColumnFlags_WidthFixed, 70.f, (ImGuiID)SortCol::Std );
        ImGui::TableSetupColumn( "CV", ImGuiTableColumnFlags_WidthFixed, 50.f, (ImGuiID)SortCol::CV );
        ImGui::TableSetupColumn( "calls", ImGuiTableColumnFlags_WidthFixed, 60.f, (ImGuiID)SortCol::Calls );
        ImGui::TableSetupColumn( "total", ImGuiTableColumnFlags_WidthFixed, 80.f, (ImGuiID)SortCol::Total );
        ImGui::TableSetupColumn( "MB/call", ImGuiTableColumnFlags_WidthFixed, 70.f, (ImGuiID)SortCol::Bytes );
        ImGui::TableSetupColumn( "GB/s", ImGuiTableColumnFlags_WidthFixed, 70.f, (ImGuiID)SortCol::GBs );
        ImGui::TableSetupColumn( "% peak", ImGuiTableColumnFlags_WidthFixed, 115.f, (ImGuiID)SortCol::PctPeak );
        if ( has_reference_ ) ImGui::TableSetupColumn( "delta", ImGuiTableColumnFlags_WidthFixed, 60.f, (ImGuiID)SortCol::Delta );
        ImGui::TableSetupScrollFreeze( 0, 1 );
        ImGui::TableHeadersRow();

        // Re-sort rows per the header's current sort spec (clicking a header
        // flips it). Grouped view sorts within each stage group.
        if ( ImGuiTableSortSpecs* sort_specs = ImGui::TableGetSortSpecs() ) {
            if ( sort_specs->SpecsCount > 0 ) {
                const auto& spec = sort_specs->Specs[0];
                const SortCol col = (SortCol)spec.ColumnUserID;
                const bool asc  = ( spec.SortDirection == ImGuiSortDirection_Ascending );

                auto keyLess = [&]( const Row& a, const Row& b ) -> int {
                    switch ( col ) {
                        case SortCol::Name:    return a.name < b.name ? -1 : ( a.name > b.name ? 1 : 0 );
                        case SortCol::Percent: return a.percent < b.percent ? -1 : ( a.percent > b.percent ? 1 : 0 );
                        case SortCol::Mean:    return a.mean_us < b.mean_us ? -1 : ( a.mean_us > b.mean_us ? 1 : 0 );
                        case SortCol::Min:     return a.min_us < b.min_us ? -1 : ( a.min_us > b.min_us ? 1 : 0 );
                        case SortCol::Max:     return a.max_us < b.max_us ? -1 : ( a.max_us > b.max_us ? 1 : 0 );
                        case SortCol::Std:     return a.std_us < b.std_us ? -1 : ( a.std_us > b.std_us ? 1 : 0 );
                        case SortCol::CV:      return a.cv < b.cv ? -1 : ( a.cv > b.cv ? 1 : 0 );
                        case SortCol::Calls:   return a.calls < b.calls ? -1 : ( a.calls > b.calls ? 1 : 0 );
                        case SortCol::Total:   return a.total_us < b.total_us ? -1 : ( a.total_us > b.total_us ? 1 : 0 );
                        case SortCol::Bytes:   return a.bytes < b.bytes ? -1 : ( a.bytes > b.bytes ? 1 : 0 );
                        case SortCol::GBs:     return a.gbs < b.gbs ? -1 : ( a.gbs > b.gbs ? 1 : 0 );
                        case SortCol::PctPeak: return a.pct_peak < b.pct_peak ? -1 : ( a.pct_peak > b.pct_peak ? 1 : 0 );
                        case SortCol::Delta: {
                            double da = a.has_delta ? a.delta_pct : -1e300;
                            double db = b.has_delta ? b.delta_pct : -1e300;
                            return da < db ? -1 : ( da > db ? 1 : 0 );
                        }
                    }
                    return 0;
                };

                if ( grouped_ ) {
                    std::stable_sort( rows.begin(), rows.end(), [&]( const Row& a, const Row& b ) {
                        const int gr = groupRank( a.group ) - groupRank( b.group );
                        if ( gr != 0 ) return gr < 0;
                        const int c = keyLess( a, b );
                        return asc ? c < 0 : c > 0;
                    } );
                } else {
                    std::stable_sort( rows.begin(), rows.end(), [&]( const Row& a, const Row& b ) {
                        const int c = keyLess( a, b );
                        return asc ? c < 0 : c > 0;
                    } );
                }
                sort_specs->SpecsDirty = false;
            }
        }

        if ( selected_name_.empty() && !rows.empty() ) selected_name_ = rows[0].name;

        // Precompute per-group sums once (avoids the O(n²) rescan per group row).
        std::map<Group, double> group_sum;
        std::map<Group, int>    group_count;
        for ( const auto& r : rows ) {
            group_sum[r.group] += r.mean_us;
            group_count[r.group]++;
        }

        Group last_group = Group::Other;
        bool  first_group = true;
        for ( const auto& r : rows ) {
            if ( grouped_ && ( first_group || r.group != last_group ) ) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                ImGui::TextColored( Theme::accent(), "%s   (%d kernels, %.1f us/step)",
                                    groupName( r.group ), group_count[r.group], group_sum[r.group] );
                last_group = r.group;
                first_group = false;
            }

            ImGui::TableNextRow();
            bool is_sel = ( r.name == selected_name_ );
            if ( ImGui::TableSetColumnIndex( 0 ) ) {
                if ( ImGui::Selectable( r.name.c_str(), &is_sel, ImGuiSelectableFlags_SpanAllColumns ) )
                    selected_name_ = r.name;
            }
            if ( ImGui::TableSetColumnIndex( 1 ) ) {
                ImGui::ProgressBar( (float)( total_mean > 0.0 ? r.mean_us / total_mean : 0.0 ), ImVec2( 60.f, 0.f ) );
                ImGui::SameLine();
                ImGui::Text( "%.1f%%", r.percent );
            }
            if ( ImGui::TableSetColumnIndex( 2 ) ) ImGui::Text( "%.1f", r.mean_us );
            if ( ImGui::TableSetColumnIndex( 3 ) ) ImGui::Text( "%.1f", r.min_us );
            if ( ImGui::TableSetColumnIndex( 4 ) ) ImGui::Text( "%.1f", r.max_us );
            if ( ImGui::TableSetColumnIndex( 5 ) ) ImGui::Text( "%.1f", r.std_us );
            if ( ImGui::TableSetColumnIndex( 6 ) ) ImGui::Text( "%.1f", r.cv );
            if ( ImGui::TableSetColumnIndex( 7 ) ) ImGui::Text( "%lld", r.calls );
            if ( ImGui::TableSetColumnIndex( 8 ) ) ImGui::Text( "%.0f", r.total_us );
            if ( ImGui::TableSetColumnIndex( 9 ) ) {
                if ( r.bytes ) ImGui::Text( "%.2f", double( r.bytes ) / ( 1024.0 * 1024.0 ) );
                else ImGui::TextDisabled( "-" );
            }
            if ( ImGui::TableSetColumnIndex( 10 ) ) {
                if ( r.gbs > 0.0 ) ImGui::Text( "%.1f", r.gbs );
                else ImGui::TextDisabled( "-" );
            }
            if ( ImGui::TableSetColumnIndex( 11 ) ) {
                // No measured device bandwidth -> no percentage. Showing 0%
                // would read as "this kernel achieves nothing".
                if ( peak_gbs <= 0.0 ) {
                    ImGui::TextDisabled( "-" );
                } else {
                    // Green near the roof (bandwidth-bound, nothing to win),
                    // red far from it (worth a look).
                    const float frac = (float)std::min( 1.0, r.pct_peak / 100.0 );
                    const ImVec4 col = frac > 0.7f   ? Theme::success()
                                       : frac > 0.4f ? Theme::warning()
                                                     : Theme::danger();
                    ImGui::PushStyleColor( ImGuiCol_PlotHistogram, col );
                    ImGui::ProgressBar( frac, ImVec2( 60.f, 0.f ), "" );
                    ImGui::PopStyleColor();
                    ImGui::SameLine();
                    ImGui::Text( "%.0f%%", r.pct_peak );
                }
            }
            if ( has_reference_ && ImGui::TableSetColumnIndex( 12 ) ) {
                if ( r.has_delta ) {
                    const ImVec4 col = r.delta_pct <= 0.0 ? Theme::success() : Theme::danger();
                    ImGui::TextColored( col, "%+.1f%%", r.delta_pct );
                } else {
                    ImGui::TextDisabled( "-" );
                }
            }
        }
        ImGui::EndTable();
    }

    ImGui::Separator();

    // Detail: histogram / trend of the selected kernel.
    if ( selected_name_.empty() ) {
        ImGui::TextDisabled( "Select a kernel to inspect its distribution and trend." );
    } else {
        ImGui::Text( "Detail: %s", selected_name_.c_str() );
        ImGui::SameLine();
        static const SegmentItem kDetailItems[] = { { "Histogram", Theme::accent() },
                                                   { "Trend", Theme::accent() } };
        int mode = (int)detail_mode_;
        if ( segmentedSingle( "##bench_mode", kDetailItems, 2, mode ) )
            detail_mode_ = (DetailMode)mode;
        attachTooltip( "Histogram: distribution of the windowed samples.\n"
                       "Trend: rolling mean with min/max envelope — shows drift over the run." );

        auto it = all_times.find( selected_name_ );
        if ( it != all_times.end() && !it->second.empty() ) {
            const auto& raw = it->second;
            const int total = (int)raw.size();
            // Same warmup the table's aggregate used (frozen or live), so the
            // detail plot and the row it belongs to describe the same samples.
            int start = std::min( frozen_view ? stopped_.warmup : sys.benchmark.warmup, total );
            int n = total - start;
            n = std::min( n, hist_window_ );
            const int off = total - n;

            std::vector<float> xs( std::max( n, 0 ) ), ys( std::max( n, 0 ) );
            for ( int i = 0; i < n; ++i ) {
                xs[i] = (float)i;
                ys[i] = (float)( raw[off + i] * 1e6 );
            }

            if ( n == 0 ) {
                ImGui::TextDisabled( "No samples in the current window." );
            } else if ( detail_mode_ == DetailMode::Histogram ) {
                const int bins = 40;
                float lo = *std::min_element( ys.begin(), ys.end() );
                float hi = *std::max_element( ys.begin(), ys.end() );
                if ( hi - lo < 1e-9f ) hi = lo + 1e-9f;
                std::vector<float> bc( bins ), bv( bins, 0.f );
                for ( int b = 0; b < bins; ++b ) bc[b] = lo + ( hi - lo ) * ( b + 0.5f ) / bins;
                for ( float v : ys ) {
                    int b = (int)( ( v - lo ) / ( hi - lo ) * bins );
                    b = std::clamp( b, 0, bins - 1 );
                    bv[b] += 1.f;
                }
                if ( ImPlot::BeginPlot( "##bench_hist", ImVec2( -1.f, 150.f ) ) ) {
                    ImPlot::SetupAxes( "time [us]", "count" );
                    ImPlot::PlotBars( "##count", bc.data(), bv.data(), bins, ( hi - lo ) / bins * 0.8f );
                    ImPlot::EndPlot();
                }
            } else {
                const int roll = std::max( 1, std::min( 25, n ) );
                std::vector<float> rmean( n ), rmin( n ), rmax( n );
                for ( int i = 0; i < n; ++i ) {
                    const int rlo = std::max( 0, i - roll + 1 );
                    float s = 0.f, mn = ys[i], mx = ys[i];
                    for ( int j = rlo; j <= i; ++j ) {
                        s += ys[j];
                        mn = std::min( mn, ys[j] );
                        mx = std::max( mx, ys[j] );
                    }
                    const int cnt = i - rlo + 1;
                    rmean[i] = s / cnt;
                    rmin[i]  = mn;
                    rmax[i]  = mx;
                }
                if ( ImPlot::BeginPlot( "##bench_trend", ImVec2( -1.f, 150.f ) ) ) {
                    ImPlot::SetupAxes( "sample", "us" );
                    ImPlot::SetupLegend( ImPlotLocation_NorthWest );
                    ImPlot::PlotShaded( "min/max", xs.data(), rmin.data(), rmax.data(), n );
                    ImPlot::PlotLine( "roll. mean", xs.data(), rmean.data(), n );
                    ImPlot::EndPlot();
                }
            }
        }
    }

    // Roofline.
    //
    // Each kernel as a point: arithmetic intensity against the compute rate it
    // achieved, with the memory-bandwidth roof drawn through it. A point ON the
    // roof is bandwidth-bound and already finished; a point well BELOW it is
    // leaving something on the table and is where optimisation effort pays.
    if ( peak_gbs > 0.0 && ImGui::CollapsingHeader( "Roofline" ) ) {
        std::vector<double> xs, ys;
        // The selected kernel, plotted as its own series so it is visible among
        // the rest. Selecting a row in the table above and not being able to
        // find it in the plot made the two views hard to use together.
        std::vector<double> sel_x, sel_y;
        bool selected_plotted = false;
        xs.reserve( rows.size() );
        ys.reserve( rows.size() );
        double x_min = 1e30, x_max = 1e-30, y_max = 1e-30;
        for ( const auto& st : stats ) {
            const double x = st.intensity();
            const double y = st.achievedGFlops();
            // A kernel with no counted float ops (a pure copy, a halo shuffle)
            // has no place on a log-log compute plot — it would sit at x=0.
            if ( x <= 0.0 || y <= 0.0 ) continue;
            if ( st.name == selected_name_ ) {
                sel_x.push_back( x );
                sel_y.push_back( y );
                selected_plotted = true;
            }
            xs.push_back( x );
            ys.push_back( y );
            x_min = std::min( x_min, x );
            x_max = std::max( x_max, x );
            y_max = std::max( y_max, y );
        }

        if ( xs.empty() ) {
            ImGui::TextDisabled( "No kernel reports floating-point work — the roofline needs op counts." );
        } else {
            // Roof: GFLOP/s = intensity x bandwidth, a straight line through the
            // origin on linear axes and a slope-1 line on log-log.
            const double roof_x0 = x_min * 0.5, roof_x1 = x_max * 2.0;
            const double roof[2] = { roof_x0 * peak_gbs, roof_x1 * peak_gbs };
            const double roof_x[2] = { roof_x0, roof_x1 };

            if ( ImPlot::BeginPlot( "##bench_roofline", ImVec2( -1.f, 220.f ) ) ) {
                ImPlot::SetupAxes( "arithmetic intensity [flop/byte]", "achieved [GFLOP/s]" );
                ImPlot::SetupAxisScale( ImAxis_X1, ImPlotScale_Log10 );
                ImPlot::SetupAxisScale( ImAxis_Y1, ImPlotScale_Log10 );
                ImPlot::SetupLegend( ImPlotLocation_NorthWest );
                ImPlot::PlotLine( "memory roof", roof_x, roof, 2 );
                // PlotScatter draws markers by default, which is what we want here.
                ImPlot::PlotScatter( "kernels", xs.data(), ys.data(), (int)xs.size() );
                // Drawn last so it sits on top of the general cloud, and named
                // after the kernel so the legend identifies it.
                if ( selected_plotted )
                    ImPlot::PlotScatter( selected_name_.c_str(), sel_x.data(), sel_y.data(), (int)sel_x.size() );
                ImPlot::EndPlot();
            }
            attachTooltip( "Roof = measured bandwidth x arithmetic intensity.\n"
                           "Op counts are STATIC and PRE-OPTIMIZER (counted from PTX / SPIR-V),\n"
                           "so treat the absolute GFLOP/s as indicative and compare kernels\n"
                           "against each other rather than against a datasheet." );
            ImGui::SameLine();
            ImGui::TextDisabled( "(%zu of %zu kernels have counted float work)", xs.size(), stats.size() );
            if ( !selected_name_.empty() && !selected_plotted ) {
                ImGui::SameLine();
                ImGui::TextDisabled( "— '%s' has no counted float work, so it is not on the plot",
                                     selected_name_.c_str() );
            }
        }
    }
}

namespace {

// One results section as a table. Mirrors the columns of the text report so a
// screenshot and the .txt say the same thing.
void isolatedTable( const char* id, const char* title, const std::vector<PHOENIX::BenchKernels::Row>& rows,
                    bool cold_on, double peak_gbs ) {
    if ( rows.empty() ) return;
    if ( !ImGui::CollapsingHeader( title, ImGuiTreeNodeFlags_DefaultOpen ) ) return;

    const int ncols = cold_on ? 7 : 5;
    if ( !ImGui::BeginTable( id, ncols, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchProp ) )
        return;
    ImGui::TableSetupColumn( "kernel" );
    ImGui::TableSetupColumn( "n/step", ImGuiTableColumnFlags_WidthFixed, 55.f );
    ImGui::TableSetupColumn( "hot us", ImGuiTableColumnFlags_WidthFixed, 70.f );
    if ( cold_on ) ImGui::TableSetupColumn( "cold us", ImGuiTableColumnFlags_WidthFixed, 70.f );
    ImGui::TableSetupColumn( "MB/call", ImGuiTableColumnFlags_WidthFixed, 70.f );
    ImGui::TableSetupColumn( "hot GB/s", ImGuiTableColumnFlags_WidthFixed, 75.f );
    if ( cold_on ) ImGui::TableSetupColumn( "% peak", ImGuiTableColumnFlags_WidthFixed, 90.f );
    ImGui::TableHeadersRow();

    for ( const auto& r : rows ) {
        ImGui::TableNextRow();
        int col = 0;
        if ( ImGui::TableSetColumnIndex( col++ ) ) {
            ImGui::TextUnformatted( r.name.c_str() );
            if ( !r.note.empty() ) {
                ImGui::SameLine();
                ImGui::TextDisabled( "%s", r.note.c_str() );
            }
        }
        if ( ImGui::TableSetColumnIndex( col++ ) ) ImGui::Text( "%d", r.launches_per_step );
        if ( ImGui::TableSetColumnIndex( col++ ) ) ImGui::Text( "%.3f", r.hot.median_us );
        if ( cold_on && ImGui::TableSetColumnIndex( col++ ) ) {
            if ( r.coldWithinNoise() ) {
                // Cold at or below hot cannot be real. Showing the number in a
                // muted colour with the reason beats printing it as though the
                // kernel got faster when its cache was thrown away.
                ImGui::TextDisabled( "%.3f", r.cold.median_us );
                if ( ImGui::IsItemHovered() )
                    ImGui::SetTooltip( "At or below the hot time, which cannot be real — the subtraction\n"
                                       "was swamped by the eviction sweep's own jitter.\n"
                                       "Read as 'no measurable cache penalty', not as a speed-up." );
            } else {
                ImGui::Text( "%.3f", r.cold.median_us );
            }
        }
        if ( ImGui::TableSetColumnIndex( col++ ) ) {
            if ( r.bytes_per_call ) ImGui::Text( "%.2f", double( r.bytes_per_call ) / ( 1024.0 * 1024.0 ) );
            else ImGui::TextDisabled( "-" );
        }
        if ( ImGui::TableSetColumnIndex( col++ ) ) {
            const double g = r.gbs( r.hot.median_us );
            if ( g > 0.0 ) ImGui::Text( "%.1f", g );
            else ImGui::TextDisabled( "-" );
        }
        if ( cold_on && ImGui::TableSetColumnIndex( col++ ) ) {
            const double cg = r.gbs( r.cold.median_us );
            if ( peak_gbs <= 0.0 || cg <= 0.0 ) {
                ImGui::TextDisabled( "-" );
            } else {
                const double pct = cg / peak_gbs * 100.0;
                const float frac = (float)std::min( 1.0, pct / 100.0 );
                const ImVec4 c = frac > 0.7f   ? Theme::success()
                                 : frac > 0.4f ? Theme::warning()
                                               : Theme::danger();
                ImGui::PushStyleColor( ImGuiCol_PlotHistogram, c );
                ImGui::ProgressBar( frac, ImVec2( 45.f, 0.f ), "" );
                ImGui::PopStyleColor();
                ImGui::SameLine();
                ImGui::Text( "%.0f%%", pct );
            }
        }
    }
    ImGui::EndTable();
}

} // namespace

void BenchmarkWindow::renderIsolatedTab( GuiContext& ctx ) {
    auto& sys = ctx.system();
    // Edited without a ScopedSolverPause, unlike the live-sampling tab's fields:
    // nothing on the solver's step path reads benchmark.kernels. It is consumed
    // only by BenchKernels::measure, which runs below with the solver parked.
    auto& cfg = sys.benchmark.kernels;

    ImGui::TextDisabled( "Each kernel timed ALONE, in batches — no measurement overhead." );
    if ( ImGui::IsItemHovered() )
        ImGui::SetTooltip( "The same measurement `--benchmark kernels` performs, run here against the\n"
                           "live solver. Launches are batched into one plan and the total divided, so\n"
                           "no timing events or timestamp queries are involved and the numbers carry\n"
                           "no observer overhead on either backend.\n\n"
                           "Running this PAUSES the simulation for the duration, advances it by one\n"
                           "step (used to learn which kernels this configuration launches), and\n"
                           "re-records the execution plan afterwards. The physics is not disturbed\n"
                           "beyond that single step." );

    // --- group bodies -------------------------------------------------------
    auto body_protocol = [&]() {
        // Knobs (the same set --benchmark kernels parses).
        (void)inlineInt( "warmup", "##kb_warmup", &cfg.warmup, 0, std::numeric_limits<int>::max(), 90.f );
        attachTooltip( "Untimed batch replays before measuring: module/pipeline load and clock boost." );
        ImGui::SameLine();
        (void)inlineInt( "batch", "##kb_batch", &cfg.batch, 1, 4096, 90.f );
        attachTooltip( "Launches recorded into one plan per replay.\n"
                       "This is what amortises the backend's per-submit cost — on Vulkan a launch\n"
                       "outside a recorded plan blocks on a fence for ~100 us, comparable to the\n"
                       "kernels being measured. Larger is more accurate and slower." );
        ImGui::SameLine();
        (void)inlineInt( "reps", "##kb_reps", &cfg.reps, 1, 10000, 90.f );
        attachTooltip( "Timed replays of the batch; the median of these is reported." );

        (void)inlineInt( "max sum order", "##kb_maxorder", &cfg.maxorder, 0, 32, 90.f );
        attachTooltip( "Highest summation order to sweep. 0 = this iterator's k_max.\n"
                       "Higher sweeps past what the current --solver scheme uses, which is the point:\n"
                       "the cost curve tells you what a higher-order iterator would cost." );
        ImGui::SameLine();
        (void)toggleChip( "cold column##kb", cfg.cold, Theme::accent() );
        attachTooltip( "Also measure each kernel with L2 evicted between launches.\n"
                       "Roughly doubles the run time. Approximate and noise-limited — see the\n"
                       "noise floor reported with the results." );
        ImGui::SameLine();
        (void)inlineInt( "flush MB", "##kb_flushmb", &cfg.flushmb, 0, 8192, 90.f );
        attachTooltip( "Size of the buffer swept to evict L2 for the cold column.\n"
                       "0 = twice the device's reported L2 cache size." );

        // Clamp to sane values: these feed loop bounds and buffer sizes.
        cfg.warmup = std::max( 0, cfg.warmup );
        cfg.batch = std::clamp( cfg.batch, 1, 4096 );
        cfg.reps = std::clamp( cfg.reps, 1, 10000 );
        cfg.maxorder = std::clamp( cfg.maxorder, 0, 32 );
        cfg.flushmb = std::clamp( cfg.flushmb, 0, 8192 );
    };

    auto body_actions = [&]() {
        // BenchKernels::measure drives the live dispatcher, so it needs a solver.
        {
            ScopedDisabled lock( !ctx.hasSolver() );
            if ( accentButton( "Run isolated benchmark##kb", ImVec2( 220.f, 0.f ) ) && ctx.hasSolver() ) {
            // Park the solver for the whole measurement. This drives the dispatcher
            // directly — recording plans, submitting batches, tearing them down —
            // so nothing else may touch the device while it runs. ScopedSolverPause
            // is the same handshake every other solver-state mutation uses.
            isolated_status_ = "measuring...";
            const auto t0 = std::chrono::steady_clock::now();
            {
                ScopedSolverPause pause( ctx.solver_ctl );
                isolated_ = PHOENIX::BenchKernels::measure( ctx.solver(), sys );
            }
            isolated_elapsed_s_ =
                std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
            isolated_has_results_ = !isolated_.step.empty();
            isolated_status_ = isolated_has_results_
                                   ? ""
                                   : "No kernels measured — see the console for why.";
        }
        }
        attachTooltip( "Pauses the simulation, measures every kernel, then resumes.\n"
                       "Takes a few seconds; longer with the cold column on." );

        if ( isolated_has_results_ ) {
            ImGui::SameLine();
            if ( ghostButton( "Export report...##kb" ) ) {
                nfdchar_t* out = nullptr;
                if ( NFD_PickFolder( &out, nullptr ) == NFD_OKAY ) {
                    const std::string run_id = PHOENIX::BenchmarkExport::makeRunId();
                    std::string dir = out;
                    if ( !dir.empty() && dir.back() != '/' && dir.back() != '\\' ) dir += '/';
                    const std::string path = dir + "kernel_bench_" + run_id + ".txt";
                    std::ofstream f( path );
                    if ( f.is_open() ) {
                        // The same text the CLI mode writes — one formatter, so the
                        // GUI export and the CLI report can never disagree.
                        f << PHOENIX::BenchKernels::formatReport( isolated_, sys, run_id );
                        isolated_export_status_ = "Wrote " + path;
                    } else {
                        isolated_export_status_ = "ERROR: cannot write " + path;
                    }
                    NFD_FreePath( out );
                }
            }
        }
        if ( !isolated_status_.empty() ) {
            ImGui::SameLine();
            ImGui::TextDisabled( "%s", isolated_status_.c_str() );
        }
        if ( !isolated_export_status_.empty() )
            ImGui::TextDisabled( "%s", isolated_export_status_.c_str() );
    };

    ImGui::SeparatorText( "Protocol" );
    body_protocol();

    ImGui::SeparatorText( "Actions" );
    body_actions();

    if ( !isolated_has_results_ ) {
        ImGui::Separator();
        ImGui::TextWrapped( "No results yet. Press 'Run isolated benchmark' — the simulation pauses for a few "
                            "seconds while each kernel is measured on its own." );
        return;
    }

    ImGui::SeparatorText( "Per-step totals" );
    {
        const double hot = isolated_.hotStepTotalUs();
        ImGui::Text( "hot: %.1f us/step", hot );
        if ( isolated_.cold_available ) {
            ImGui::SameLine();
            ImGui::Text( "  cold: %.1f us/step", isolated_.coldStepTotalUs() );
            ImGui::SameLine();
            ImGui::TextDisabled( "(cold resolution +/- %.2f us)", isolated_.cold_noise_floor_us );
        }
        ImGui::SameLine();
        ImGui::TextDisabled( "| %d launches, %d distinct kernels | measured in %.1f s",
                             isolated_.captured_launches, isolated_.distinct_kernels, isolated_elapsed_s_ );

        // The cross-check that gives these numbers meaning: the live per-step
        // wall time. The hot total must sit below it, since a step also does
        // host work and submission that this measurement excludes.
        // Same frozen-copy rule as the live-sampling tab: TimeIt is global, so
        // once this session has no solver the run's own wall time is the copy
        // taken at stop, not whatever the store holds by then.
        const bool   frozen_view = !ctx.hasSolver() && stopped_.valid;
        const double live_wall = PHOENIX::TimeIt::wallElapsed() > 0.0 ? PHOENIX::TimeIt::wallElapsed()
                                                                     : PHOENIX::TimeIt::totalRuntime();
        const double wall_s = frozen_view ? stopped_.wall_s : live_wall;
        const size_t total_it = (size_t)sys.iteration;
        const size_t start_it = PHOENIX::TimeIt::wallStartIter();
        const size_t iters  = frozen_view ? stopped_.iterations : ( total_it > start_it ? total_it - start_it : total_it );
        const double step_us = ( wall_s > 0.0 && iters > 0 ) ? wall_s * 1.0e6 / double( iters ) : 0.0;
        if ( step_us > 0.0 ) {
            const bool sane = hot < step_us;
            ImGui::TextColored( sane ? Theme::success() : Theme::danger(),
                                "run's actual step time: %.1f us  ->  kernels are %.0f%% of it%s", step_us,
                                hot / step_us * 100.0, sane ? "" : "   (IMPOSSIBLE - measurement suspect)" );
            attachTooltip( "The kernel total must come in below the real per-step wall time: a step\n"
                           "also does host work, parameter uploads and submission that this mode\n"
                           "deliberately excludes.\n\n"
                           "The gap is what the run spends OUTSIDE its kernels — the number to attack\n"
                           "if the kernels are already near the bandwidth roof." );
        }
    }

    ImGui::Separator();
    const bool cold_on = isolated_.cold_available;
    isolatedTable( "##kb_step", "Step kernels", isolated_.step, cold_on, isolated_.peak_gbs );
    isolatedTable( "##kb_sweep", "Summation order sweep", isolated_.sweep, cold_on, isolated_.peak_gbs );
    isolatedTable( "##kb_reduce", "Reductions", isolated_.reduce, cold_on, isolated_.peak_gbs );

    // Summation order cost curve.
    //
    // The sweep is the one section whose SHAPE matters more than its rows: it
    // answers "what would a higher-order iterator cost me", and a curve says
    // that far faster than a column of numbers.
    if ( isolated_.sweep.size() > 1 && ImGui::CollapsingHeader( "Summation cost vs order" ) ) {
        std::vector<double> xs, ys;
        xs.reserve( isolated_.sweep.size() );
        ys.reserve( isolated_.sweep.size() );
        for ( size_t i = 0; i < isolated_.sweep.size(); ++i ) {
            xs.push_back( double( i + 1 ) );
            ys.push_back( isolated_.sweep[i].hot.median_us );
        }
        if ( ImPlot::BeginPlot( "##kb_sweep_plot", ImVec2( -1.f, 180.f ) ) ) {
            ImPlot::SetupAxes( "summation order (K terms folded)", "us per launch (hot)" );
            ImPlot::PlotLine( "sum kernel", xs.data(), ys.data(), (int)xs.size() );
            if ( isolated_.iterator_sum_order > 0 ) {
                const double mx[1] = { double( isolated_.iterator_sum_order ) };
                const size_t idx = size_t( isolated_.iterator_sum_order - 1 );
                if ( idx < ys.size() ) {
                    const double my[1] = { ys[idx] };
                    ImPlot::PlotScatter( sys.iterator.c_str(), mx, my, 1 );
                }
            }
            ImPlot::EndPlot();
        }
        attachTooltip( "Cost of the summation kernel as a function of how many K terms it folds.\n"
                       "The marked point is what the current --solver scheme actually uses; the rest of\n"
                       "the curve is what a different-order iterator would cost per sum." );
    }

    if ( isolated_.peak_gbs > 0.0 )
        ImGui::TextDisabled( "device bandwidth (measured): %.0f GB/s", isolated_.peak_gbs );
    ImGui::TextDisabled( "FFT not measured: its interface takes no stream, so it cannot be batched." );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
