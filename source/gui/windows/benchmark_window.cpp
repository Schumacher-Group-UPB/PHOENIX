/**
 * @file benchmark_window.cpp
 * @brief Live-sampling and isolated kernel benchmarks, with their reports.
 */

#ifdef SFML_RENDER

#include "gui/widgets/kit.hpp"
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
#include "gui/core/icons.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Kernel family of the grouped table view, in display order.
 * @note The order is meaningful: groupRank() is the enum value itself.
 */
enum class Group { RkStages, RkSums, Fft, Sync, Rng, Other };

constexpr const char* kGroupNames[] = {
    "RK stages", "RK sums", "FFT", "Sync", "RNG", "Other",
}; ///< Display names indexed by `Group`.

/**
 * @brief Classifies a kernel family from its generated name.
 * @param[in] name [const std::string&] Generated kernel name.
 * @return [Group] Family the name belongs to; `Group::Other` when no pattern matches.
 */
Group groupOf( const std::string& name ) {
    if ( name.rfind( "Sum for K", 0 ) == 0 || name == "Sum for Error" ) return Group::RkSums;
    if ( name.size() >= 2 && name[0] == 'K' && std::isdigit( (unsigned char)name[1] ) ) return Group::RkStages;
    if ( name.rfind( "FFT", 0 ) == 0 ) return Group::Fft;
    if ( name.rfind( "Synchronization", 0 ) == 0 ) return Group::Sync;
    if ( name.rfind( "random_number", 0 ) == 0 ) return Group::Rng;
    return Group::Other;
}

/**
 * @brief Display label of a kernel family.
 * @param[in] g [Group] Kernel family.
 * @return [const char*] Static display name of the family.
 */
const char* groupName( Group g ) { return kGroupNames[(int)g]; }

/**
 * @brief Sort rank of a family: RK stages first, other last.
 * @param[in] g [Group] Kernel family.
 * @return [int] Sort rank; lower ranks sort first.
 */
int groupRank( Group g ) { return (int)g; }

/**
 * @brief One kernel's row in the live-sampling table.
 */
struct Row {
    std::string name; ///< Kernel name.
    Group       group = Group::Other; ///< Family of the kernel.
    double percent = 0.0; ///< Share of the summed mean kernel time, in percent.
    double mean_us = 0.0, min_us = 0.0, max_us = 0.0, std_us = 0.0, cv = 0.0; ///< Mean, minimum, maximum and standard deviation of the call time in microseconds, and the coefficient of variation in percent.
    long long calls = 0; ///< Number of sampled calls.
    double total_us = 0.0; ///< Summed call time in microseconds.
    bool   has_delta = false; ///< Whether a reference mean exists for this kernel.
    double delta_pct = 0.0; ///< Change of the mean time against the reference, in percent; negative is faster.

    unsigned long long bytes = 0;     ///< bytes touched per call
    double gbs = 0.0;                 ///< achieved bandwidth
    double pct_peak = 0.0;            ///< vs the measured device bandwidth, 0 = unknown
    double intensity = 0.0;           ///< arithmetic intensity, flop per byte
    bool   has_gbs_delta = false; ///< Whether a reference bandwidth exists for this kernel.
    double gbs_delta_pct = 0.0; ///< Change of the achieved bandwidth against the reference, in percent.
};

}

void BenchmarkWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    if ( !beginWindow( ctx, "Benchmarking##bench", &open, 0, WindowSize::Large ) ) {
        endWindow();
        return;
    }

    const bool live_ok = liveInstrumentationSupported( ctx );
    if ( !live_ok ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::warning() );
        ImGui::TextWrapped( "Live benchmarking is not available on the '%s' backend. Run\n"
                            "'PHOENIX --benchmark kernels ...' headless instead, which works on every backend.",
                            ctx.system().backend.c_str() );
        ImGui::PopStyleColor();
        attachTooltip( "Live benchmarking = instrumenting the running execution plan with timestamp nodes\n"
                       "(Dispatcher::invalidate) plus the bandwidth probe. The headless '--benchmark kernels'\n"
                       "mode does NOT depend on this capability and works on every backend." );
        ImGui::Separator();
    }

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
    const PHOENIX::BackendCapabilities* caps = PHOENIX::BackendRegistry::find( sys.backend );
    return caps ? caps->supports_live_instrumentation : true;
}

void BenchmarkWindow::captureStoppedTimings( GuiContext& ctx ) {
    const auto& sys = ctx.system();

    stopped_.times = PHOENIX::TimeIt::snapshot();

    PHOENIX::BenchmarkExport::AggregateOptions opts;
    opts.warmup = sys.benchmark.warmup;
    stopped_.stats = PHOENIX::BenchmarkExport::aggregateKernels( opts );

    stopped_.peak_gbs     = PHOENIX::KernelCostStore::peakBandwidthGBs();
    stopped_.wall_s       = PHOENIX::TimeIt::wallElapsed() > 0.0 ? PHOENIX::TimeIt::wallElapsed()
                                                                 : PHOENIX::TimeIt::totalRuntime();
    stopped_.memory_bytes = PHOENIX::TimeIt::memoryBytes();
    const size_t total_iters = (size_t)sys.iteration;
    const size_t start_iter  = PHOENIX::TimeIt::wallStartIter();
    stopped_.iterations   = total_iters > start_iter ? total_iters - start_iter : total_iters;
    stopped_.warmup       = sys.benchmark.warmup;

    stopped_.valid = !stopped_.times.empty();
}

/**
 * @brief Everything the live-sampling tab shows, derived once per frame from the timing stores.
 */
struct BenchmarkWindow::RuntimeData {
    std::vector<PHOENIX::BenchmarkExport::KernelStats> stats; ///< Aggregated per-kernel statistics.
    std::vector<Row> rows;                                    ///< Table rows, in display order after sorting.
    double total_mean = 0.0;                                  ///< Summed mean kernel time per step, in microseconds.
    double peak_gbs   = 0.0;                                  ///< Measured device bandwidth in GB/s; 0 when unknown.
    double wall_s     = 0.0;                                  ///< Wall time of the run (or the frozen run) in seconds.
    PHOENIX::BenchmarkExport::Roofline roofline;              ///< Compulsory-traffic bound for the step.
    bool   frozen = false;                                    ///< The numbers come from a stopped run.
    std::map<std::string, std::vector<double>> times;         ///< Raw per-kernel sample series in seconds.
};

namespace {

/**
 * @brief Compares two rows on one sortable column.
 * @param[in] col [int] Column user id as set up by the table (the BenchmarkWindow::SortCol value).
 * @param[in] a [const Row&] Left row.
 * @param[in] b [const Row&] Right row.
 * @return [int] Negative when @p a sorts before @p b ascending, positive after, zero when equal.
 */
int compareRows( int col, const Row& a, const Row& b ) {
    const auto cmp = []( double x, double y ) { return x < y ? -1 : ( x > y ? 1 : 0 ); };
    switch ( col ) {
        case 0:  return a.name < b.name ? -1 : ( a.name > b.name ? 1 : 0 );
        case 1:  return cmp( a.percent, b.percent );
        case 2:  return cmp( a.mean_us, b.mean_us );
        case 3:  return cmp( a.min_us, b.min_us );
        case 4:  return cmp( a.max_us, b.max_us );
        case 5:  return cmp( a.std_us, b.std_us );
        case 6:  return cmp( a.cv, b.cv );
        case 7:  return cmp( (double)a.calls, (double)b.calls );
        case 8:  return cmp( a.total_us, b.total_us );
        case 9:  return cmp( (double)a.bytes, (double)b.bytes );
        case 10: return cmp( a.gbs, b.gbs );
        case 11: return cmp( a.pct_peak, b.pct_peak );
        case 12: return cmp( a.has_delta ? a.delta_pct : -1e300, b.has_delta ? b.delta_pct : -1e300 );
        default: return 0;
    }
}

/**
 * @brief Sorts the table rows by the table's current sort specification.
 * @param[in,out] rows [std::vector<Row>&] Rows to sort in place.
 * @param[in] grouped [bool] Keep the kernel families together, sorting inside each family.
 */
void sortRows( std::vector<Row>& rows, bool grouped ) {
    ImGuiTableSortSpecs* sort_specs = ImGui::TableGetSortSpecs();
    if ( !sort_specs || sort_specs->SpecsCount == 0 ) return;
    const auto& spec = sort_specs->Specs[0];
    const int   col  = (int)spec.ColumnUserID;
    const bool  asc  = ( spec.SortDirection == ImGuiSortDirection_Ascending );
    std::stable_sort( rows.begin(), rows.end(), [&]( const Row& a, const Row& b ) {
        if ( grouped ) {
            const int gr = groupRank( a.group ) - groupRank( b.group );
            if ( gr != 0 ) return gr < 0;
        }
        const int c = compareRows( col, a, b );
        return asc ? c < 0 : c > 0;
    } );
    sort_specs->SpecsDirty = false;
}

/**
 * @brief Draws the cells of one kernel row.
 * @param[in] r [const Row&] Row to draw.
 * @param[in] total_mean [double] Summed mean time, the denominator of the share bar.
 * @param[in] peak_gbs [double] Device bandwidth for the percent-of-peak bar; 0 hides the bar.
 * @param[in] has_reference [bool] Whether the delta column exists.
 * @param[in,out] selected [std::string&] Name of the selected kernel; set on click.
 */
void drawRowCells( const Row& r, double total_mean, double peak_gbs, bool has_reference, std::string& selected ) {
    ImGui::TableNextRow();
    bool is_sel = ( r.name == selected );
    if ( ImGui::TableSetColumnIndex( 0 ) ) {
        if ( ImGui::Selectable( r.name.c_str(), &is_sel, ImGuiSelectableFlags_SpanAllColumns ) ) selected = r.name;
    }
    if ( ImGui::TableSetColumnIndex( 1 ) ) {
        ImGui::ProgressBar( (float)( total_mean > 0.0 ? r.mean_us / total_mean : 0.0 ), ImVec2( Layout::px( 40.f ), ImGui::GetTextLineHeight() ), "" );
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
        if ( peak_gbs <= 0.0 ) {
            ImGui::TextDisabled( "-" );
        } else {
            const float  frac = (float)std::min( 1.0, r.pct_peak / 100.0 );
            const ImVec4 col  = frac > 0.7f ? Theme::success() : frac > 0.4f ? Theme::warning() : Theme::danger();
            ImGui::PushStyleColor( ImGuiCol_PlotHistogram, col );
            ImGui::ProgressBar( frac, ImVec2( Layout::px( 40.f ), ImGui::GetTextLineHeight() ), "" );
            ImGui::PopStyleColor();
            ImGui::SameLine();
            ImGui::Text( "%.0f%%", r.pct_peak );
        }
    }
    if ( has_reference && ImGui::TableSetColumnIndex( 12 ) ) {
        if ( r.has_delta )
            ImGui::TextColored( r.delta_pct <= 0.0 ? Theme::success() : Theme::danger(), "%+.1f%%", r.delta_pct );
        else
            ImGui::TextDisabled( "-" );
    }
}

/**
 * @brief Width of the kernel-name column: the longest name, bounded so one long name cannot starve the numbers.
 * @param[in] rows [const std::vector<Row>&] Rows whose names are measured.
 * @return [float] Column width in pixels.
 */
float kernelColumnWidth( const std::vector<Row>& rows ) {
    float w = Layout::px( 140.f );
    for ( const auto& r : rows ) w = std::max( w, ImGui::CalcTextSize( r.name.c_str() ).x + Layout::px( 24.f ) );
    return std::min( w, Layout::px( 340.f ) );
}

}

void BenchmarkWindow::renderSamplingSettings( GuiContext& ctx, const std::map<std::string, std::vector<double>>& all_times ) {
    auto& sys = ctx.system();

    double w_from = (double)sys.benchmark.from, w_to = (double)sys.benchmark.to;
    if ( inlineDouble( axisLabel( "Record from", Unit::Kind::Time ).c_str(), "##bench_from", &w_from, Layout::fieldSm(), "%.3g" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.benchmark.from = (PHOENIX::Type::real)w_from;
    }
    ImGui::SameLine();
    if ( inlineDouble( "to", "##bench_to", &w_to, Layout::fieldSm(), "%.3g" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.benchmark.to = (PHOENIX::Type::real)w_to;
    }
    ImGui::SameLine();
    ImGui::TextDisabled( "(0 = until the end)" );
    attachTooltip( "Only records timing between these simulation times (in ps).\nChanging this affects future recording only." );

    int warmup = sys.benchmark.warmup;
    if ( inlineInt( "Skip first samples", "##bench_warmup", &warmup, 0, std::numeric_limits<int>::max(), Layout::fieldSm() ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.benchmark.warmup = std::max( 0, warmup );
    }
    attachTooltip( "Samples discarded from the FRONT of each kernel's series before statistics.\n"
                   "The first launches of a kernel pay module/pipeline load and run at\n"
                   "pre-boost clocks, so including them biases the mean upward." );

    int iter = sys.benchmark.iter;
    if ( inlineInt( "Stop after (steps)", "##bench_iter", &iter, 0, std::numeric_limits<int>::max(), Layout::fieldSm() ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.benchmark.iter = std::max( 0, iter );
    }
    ImGui::SameLine();
    ImGui::TextDisabled( "(0 = never)" );
    attachTooltip( "Stop recording after this many steps (0 = unlimited).\n"
                   "Caps the cost of leaving benchmarking on for a long run." );

    int every = sys.benchmark.every;
    if ( inlineInt( "Sample every (steps)", "##bench_every", &every, 1, std::numeric_limits<int>::max(), Layout::fieldSm() ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.benchmark.every = std::max( 1, every );
    }
    attachTooltip( "Steps between timestamp readbacks; this is also the sampling rate.\n"
                   "Each readback costs one device synchronization, which is most of what\n"
                   "makes live sampling expensive. Raising it trades sample count (never\n"
                   "scarce) for overhead. Default 10." );

    double peak = sys.benchmark.peak_gbs;
    if ( inlineDouble( "Device peak (GB/s)", "##bench_peak", &peak, Layout::fieldSm(), "%.0f" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.benchmark.peak_gbs = std::max( 0.0, peak );
    }
    ImGui::SameLine();
    ImGui::TextDisabled( "(0 = measure)" );
    attachTooltip( "Device bandwidth the % peak column is measured against.\n"
                   "0 = the figure probed at startup with a STREAM-style copy (the honest\n"
                   "default). Set it to score against a datasheet number instead.\n"
                   "NOTE: changing this here does not re-probe; it only changes the yardstick." );

    double max_mb = sys.benchmark.maxSpaceBytes() / ( 1024.0 * 1024.0 );
    if ( inlineDouble( "Sample memory (MB)", "##bench_max_space", &max_mb, Layout::fieldSm(), "%.0f" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.benchmark.max_space = max_mb > 0.0 ? (size_t)( max_mb * 1024.0 * 1024.0 ) : 0;
    }
    attachTooltip( "Total in-memory budget for all benchmark samples (the cache cap).\n"
                   "Recording stops once this is reached, or at the end of the record window." );

    int slider_max = 512;
    for ( const auto& [key, vec] : all_times ) slider_max = std::max( slider_max, (int)vec.size() );
    hist_window_ = std::clamp( hist_window_, 10, slider_max );
    (void)inlineInt( "Statistics window", "##bench_hw", &hist_window_, 10, slider_max, Layout::fieldSm() );
    hist_window_ = std::clamp( hist_window_, 10, slider_max );
    ImGui::SameLine();
    ImGui::TextDisabled( "(recent samples)" );
    attachTooltip( "Number of recent samples used for statistics" );
}

void BenchmarkWindow::renderSamplingExport( GuiContext& ctx ) {
    if ( ghostButton( "Export JSON+CSV...##bench_export" ) ) {
        nfdchar_t* out = nullptr;
        if ( NFD_PickFolder( &out, nullptr ) == NFD_OKAY ) {
            const auto run_id = PHOENIX::BenchmarkExport::exportRun( ctx.system(), out );
            export_status_ = run_id.empty()
                                 ? "ERROR: benchmark export failed"
                                 : std::string( "Exported benchmark_" ) + run_id + ".json/.csv/_series.csv to " + out;
            NFD_FreePath( out );
        }
    }
    if ( !export_status_.empty() ) ImGui::TextWrapped( "%s", export_status_.c_str() );

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Only kernels matching" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( Layout::fieldMd() );
    char filt_buf[128];
    std::strncpy( filt_buf, ctx.system().benchmark.filter.c_str(), sizeof( filt_buf ) - 1 );
    filt_buf[sizeof( filt_buf ) - 1] = '\0';
    if ( ImGui::InputText( "##bench_filter", filt_buf, sizeof( filt_buf ) ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        ctx.system().benchmark.filter = filt_buf;
    }
    attachTooltip( "Glob ('*'/'?') applied to the JSON/CSV/series export only.\nThe table always shows every kernel." );
}

void BenchmarkWindow::renderSamplingToggle( GuiContext& ctx ) {
    auto& sys      = ctx.system();
    bool& bench_on = sys.benchmark.enabled;
    const bool live = ctx.hasSolver();

    {
        ScopedDisabled lock( !live );
        if ( labeledSwitch( "Record", bench_on, "##bench_toggle" ) && live ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            PHOENIX::TimeIt::clear();
            ctx.solver().dispatcher().invalidate();
            if ( bench_on && PHOENIX::KernelCostStore::peakBandwidthGBs() <= 0.0 ) {
                const double gbs = sys.benchmark.peak_gbs > 0.0
                                       ? sys.benchmark.peak_gbs
                                       : PHOENIX::measureBandwidthGBs( ctx.solver().dispatcher(), sys.precision, sys.block_size );
                PHOENIX::KernelCostStore::setPeakBandwidthGBs( gbs );
            }
        }
    }
    attachTooltip( "Sampling adds one device synchronization per readback (about +105%% on CUDA, +12%% on Vulkan),\n"
                   "so the numbers include the cost of measuring them. Good for a live readout and for comparing\n"
                   "kernels within one backend. For a kernel's actual cost, and for CUDA against Vulkan, use\n"
                   "the Isolated kernels tab." );
    ImGui::SameLine();
    const bool cache_full = bench_on && !sys.benchmarkingActive() && PHOENIX::TimeIt::memoryBytes() >= sys.benchmark.maxSpaceBytes();
    ImGui::TextDisabled( !live                     ? "run stopped, no recording"
                         : sys.benchmarkingActive() ? "recording (one sync per readback)"
                         : cache_full               ? "sample memory full, recording stopped"
                         : bench_on                 ? "outside the record window"
                                                    : "off, no overhead" );
}

bool BenchmarkWindow::collectRuntimeData( GuiContext& ctx, RuntimeData& d ) const {
    auto&      sys   = ctx.system();
    const bool live  = ctx.hasSolver();
    d.frozen         = !live && stopped_.valid;
    d.times          = d.frozen ? stopped_.times : ( live ? PHOENIX::TimeIt::snapshot() : std::map<std::string, std::vector<double>>{} );
    if ( d.times.empty() ) return false;

    if ( d.frozen ) {
        d.stats = stopped_.stats;
    } else {
        PHOENIX::BenchmarkExport::AggregateOptions opts;
        opts.warmup      = sys.benchmark.warmup;
        opts.max_samples = hist_window_;
        d.stats = PHOENIX::BenchmarkExport::aggregateKernels( opts );
    }
    if ( d.stats.empty() ) return false;

    for ( const auto& s : d.stats ) d.total_mean += s.mean_us;
    d.peak_gbs = d.frozen ? stopped_.peak_gbs : PHOENIX::KernelCostStore::peakBandwidthGBs();
    const double live_wall = PHOENIX::TimeIt::wallElapsed() > 0.0 ? PHOENIX::TimeIt::wallElapsed() : PHOENIX::TimeIt::totalRuntime();
    d.wall_s               = d.frozen ? stopped_.wall_s : live_wall;
    const size_t total_it  = (size_t)sys.iteration;
    const size_t start_it  = PHOENIX::TimeIt::wallStartIter();
    const size_t iters     = d.frozen ? stopped_.iterations : ( total_it > start_it ? total_it - start_it : total_it );
    d.roofline             = PHOENIX::BenchmarkExport::computeRoofline( d.stats, d.wall_s > 0.0 ? double( iters ) / d.wall_s : 0.0 );

    d.rows.reserve( d.stats.size() );
    for ( const auto& s : d.stats ) {
        Row r;
        r.name      = s.name;
        r.group     = groupOf( s.name );
        r.percent   = d.total_mean > 0.0 ? s.mean_us / d.total_mean * 100.0 : 0.0;
        r.mean_us   = s.mean_us;
        r.min_us    = s.min_us;
        r.max_us    = s.max_us;
        r.std_us    = s.std_us;
        r.cv        = s.mean_us > 0.0 ? s.std_us / s.mean_us * 100.0 : 0.0;
        r.calls     = s.calls;
        r.total_us  = s.total_us;
        r.bytes     = s.bytes();
        r.gbs       = s.achievedGBs();
        r.intensity = s.intensity();
        r.pct_peak  = d.peak_gbs > 0.0 ? r.gbs / d.peak_gbs * 100.0 : 0.0;
        if ( const auto it = reference_gbs_.find( s.name ); it != reference_gbs_.end() && it->second > 0.0 ) {
            r.has_gbs_delta = true;
            r.gbs_delta_pct = ( r.gbs - it->second ) / it->second * 100.0;
        }
        const auto it = reference_.find( s.name );
        if ( has_reference_ && it != reference_.end() && it->second > 0.0 ) {
            r.has_delta = true;
            r.delta_pct = ( s.mean_us - it->second ) / it->second * 100.0;
        }
        d.rows.push_back( std::move( r ) );
    }
    return true;
}

void BenchmarkWindow::renderRuntimeSummary( GuiContext& ctx, const RuntimeData& d ) const {
    auto& sys = ctx.system();

    double cur_step = 0.0;
    for ( const auto& [key, vec] : d.times ) {
        if ( key == "Main-Loop" || vec.empty() ) continue;
        cur_step += vec.back() * 1e6;
    }
    long long calls_total = 0;
    for ( const auto& s : d.stats ) calls_total += s.calls;

    ImGui::Text( "Step time %.1f \xC2\xB5s per step (latest %.1f \xC2\xB5s)", d.total_mean, cur_step );
    attachTooltip( "Sum of the per-kernel mean times over the statistics window, and the sum of the latest samples.\n"
                   "%lld samples over %.2f s of wall time.", calls_total, d.wall_s );
    const int shown_warmup = d.frozen ? stopped_.warmup : sys.benchmark.warmup;
    if ( shown_warmup > 0 ) {
        ImGui::SameLine();
        ImGui::TextDisabled( "(first %d samples skipped)", shown_warmup );
    }

    if ( d.roofline.bytes_per_step > 0 ) {
        const double mb = double( d.roofline.bytes_per_step ) / ( 1024.0 * 1024.0 );
        if ( d.roofline.peak_gbs > 0.0 )
            ImGui::TextDisabled( "Memory traffic %.1f MB/step on a %.0f GB/s device: ideal %.0f it/s, actual %.0f it/s (%.0f%% of ideal)",
                                 mb, d.roofline.peak_gbs, d.roofline.theoretical_it_s, d.roofline.measured_it_s,
                                 d.roofline.efficiency * 100.0 );
        else
            ImGui::TextDisabled( "Memory traffic %.1f MB/step, actual %.0f it/s (device bandwidth not measured: run with --benchmark)",
                                 mb, d.roofline.measured_it_s );
        attachTooltip( "Traffic is COMPULSORY: one pass over each bound buffer.\n"
                       "Real DRAM traffic can exceed it (cache misses on the halo stencil) or\n"
                       "undercut it (L2 reuse), so 'ideal' is an upper bound on speed and the\n"
                       "percentage is the fraction of that ideal reached, not a hardware\n"
                       "utilisation figure." );
    }
}

void BenchmarkWindow::renderReferenceRow( RuntimeData& d ) {
    if ( !has_reference_ ) {
        if ( ghostButton( "Set reference##bench_ref" ) ) {
            reference_.clear();
            for ( const auto& s : d.stats ) {
                reference_[s.name]     = s.mean_us;
                reference_gbs_[s.name] = s.achievedGBs();
            }
            has_reference_ = true;
        }
        attachTooltip( "Captures the current per-kernel means; the table then shows a delta against this baseline." );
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
}

void BenchmarkWindow::renderKernelTable( RuntimeData& d, float height ) {
    const int ncols = has_reference_ ? 13 : 12;
    const ImGuiTableFlags flags = ImGuiTableFlags_Sortable | ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders |
                                  ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX | ImGuiTableFlags_Resizable;
    if ( !ImGui::BeginTable( "##bench_table", ncols, flags, ImVec2( 0.f, height ) ) ) return;

    const ImGuiTableColumnFlags fixed = ImGuiTableColumnFlags_WidthFixed;
    const auto col = [&]( const char* label, ImGuiTableColumnFlags f, float w, SortCol id ) {
        ImGui::TableSetupColumn( label, f, Layout::px( w ), (ImGuiID)id );
    };
    ImGui::TableSetupColumn( "Kernel", fixed, kernelColumnWidth( d.rows ), (ImGuiID)SortCol::Name );
    col( "Share",      fixed | ImGuiTableColumnFlags_DefaultSort, 110.f, SortCol::Percent );
    col( "Mean (\xC2\xB5s)",  fixed, 100.f, SortCol::Mean );
    col( "Min",        fixed, 70.f,  SortCol::Min );
    col( "Max",        fixed, 70.f,  SortCol::Max );
    col( "Std",        fixed, 70.f,  SortCol::Std );
    col( "CV (%)",     fixed, 80.f,  SortCol::CV );
    col( "Calls",      fixed, 70.f,  SortCol::Calls );
    col( "Total (\xC2\xB5s)", fixed, 105.f, SortCol::Total );
    col( "MB/call",    fixed, 85.f,  SortCol::Bytes );
    col( "GB/s",       fixed, 70.f,  SortCol::GBs );
    col( "% peak",     fixed, 110.f, SortCol::PctPeak );
    if ( has_reference_ ) col( "Delta", fixed, 75.f, SortCol::Delta );
    ImGui::TableSetupScrollFreeze( 1, 1 );
    ImGui::TableHeadersRow();

    sortRows( d.rows, grouped_ );
    if ( selected_name_.empty() && !d.rows.empty() ) selected_name_ = d.rows[0].name;

    std::map<Group, double> group_sum;
    std::map<Group, int>    group_count;
    for ( const auto& r : d.rows ) {
        group_sum[r.group] += r.mean_us;
        group_count[r.group]++;
    }

    Group last_group  = Group::Other;
    bool  first_group = true;
    for ( const auto& r : d.rows ) {
        if ( grouped_ && ( first_group || r.group != last_group ) ) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 );
            ImGui::TextColored( Theme::accent(), "%s (%d)", groupName( r.group ), group_count[r.group] );
            attachTooltip( "%d kernels, %.1f us per step together", group_count[r.group], group_sum[r.group] );
            last_group  = r.group;
            first_group = false;
        }
        drawRowCells( r, d.total_mean, d.peak_gbs, has_reference_, selected_name_ );
    }
    ImGui::EndTable();
}

void BenchmarkWindow::renderKernelDetail( GuiContext& ctx, const RuntimeData& d ) {
    if ( selected_name_.empty() ) {
        ImGui::TextDisabled( "Select a kernel to see its distribution and trend." );
        return;
    }
    ImGui::AlignTextToFramePadding();
    ImGui::Text( "Detail: %s", selected_name_.c_str() );
    ImGui::SameLine();
    static const SegmentItem kDetailItems[] = { { "Histogram", Theme::accent() }, { "Trend", Theme::accent() } };
    int mode = (int)detail_mode_;
    if ( segmentedSingle( "##bench_mode", kDetailItems, 2, mode ) ) detail_mode_ = (DetailMode)mode;
    attachTooltip( "Histogram: distribution of the windowed samples.\n"
                   "Trend: rolling mean with min/max envelope, which shows drift over the run." );

    const auto it = d.times.find( selected_name_ );
    if ( it == d.times.end() || it->second.empty() ) return;
    const auto& raw   = it->second;
    const int   total = (int)raw.size();
    const int   start = std::min( d.frozen ? stopped_.warmup : ctx.system().benchmark.warmup, total );
    const int   n     = std::min( total - start, hist_window_ );
    const int   off   = total - n;
    if ( n <= 0 ) {
        ImGui::TextDisabled( "No samples in the current window." );
        return;
    }

    std::vector<float> xs( n ), ys( n );
    for ( int i = 0; i < n; ++i ) {
        xs[i] = (float)i;
        ys[i] = (float)( raw[off + i] * 1e6 );
    }
    const float  below = d.peak_gbs > 0.0 ? ImGui::GetFrameHeightWithSpacing() + ImGui::GetStyle().ItemSpacing.y : 0.f;
    const ImVec2 plot_size( -1.f, std::max( Layout::px( 120.f ), ImGui::GetContentRegionAvail().y - below ) );

    if ( detail_mode_ == DetailMode::Histogram ) {
        constexpr int bins = 40;
        float lo = *std::min_element( ys.begin(), ys.end() );
        float hi = *std::max_element( ys.begin(), ys.end() );
        if ( hi - lo < 1e-9f ) hi = lo + 1e-9f;
        std::vector<float> bc( bins ), bv( bins, 0.f );
        for ( int b = 0; b < bins; ++b ) bc[b] = lo + ( hi - lo ) * ( b + 0.5f ) / bins;
        for ( float v : ys ) bv[std::clamp( (int)( ( v - lo ) / ( hi - lo ) * bins ), 0, bins - 1 )] += 1.f;
        if ( ImPlot::BeginPlot( "##bench_hist", plot_size ) ) {
            ImPlot::SetupAxes( axisLabel( "Call time", "\xC2\xB5s" ).c_str(), "Samples" );
            ImPlot::PlotBars( "##count", bc.data(), bv.data(), bins, ( hi - lo ) / bins * 0.8f );
            ImPlot::EndPlot();
        }
        return;
    }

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
        rmean[i] = s / float( i - rlo + 1 );
        rmin[i]  = mn;
        rmax[i]  = mx;
    }
    if ( ImPlot::BeginPlot( "##bench_trend", plot_size ) ) {
        ImPlot::SetupAxes( "Sample", axisLabel( "Call time", "\xC2\xB5s" ).c_str() );
        ImPlot::SetupLegend( ImPlotLocation_NorthWest );
        ImPlot::PlotShaded( "min/max", xs.data(), rmin.data(), rmax.data(), n );
        ImPlot::PlotLine( "rolling mean", xs.data(), rmean.data(), n );
        ImPlot::EndPlot();
    }
}

void BenchmarkWindow::renderRoofline( const RuntimeData& d ) const {
    std::vector<double> xs, ys, sel_x, sel_y;
    double x_min = 1e30, x_max = 1e-30;
    for ( const auto& st : d.stats ) {
        const double x = st.intensity();
        const double y = st.achievedGFlops();
        if ( x <= 0.0 || y <= 0.0 ) continue;
        if ( st.name == selected_name_ ) {
            sel_x.push_back( x );
            sel_y.push_back( y );
        }
        xs.push_back( x );
        ys.push_back( y );
        x_min = std::min( x_min, x );
        x_max = std::max( x_max, x );
    }
    if ( xs.empty() ) {
        ImGui::TextDisabled( "No kernel reports floating-point work, so there is no roofline." );
        return;
    }
    const double roof_x[2] = { x_min * 0.5, x_max * 2.0 };
    const double roof[2]   = { roof_x[0] * d.peak_gbs, roof_x[1] * d.peak_gbs };
    if ( ImPlot::BeginPlot( "##bench_roofline", ImVec2( -1.f, Layout::px( 220.f ) ) ) ) {
        ImPlot::SetupAxes( "Arithmetic intensity (flop/byte)", "Achieved (GFLOP/s)" );
        ImPlot::SetupAxisScale( ImAxis_X1, ImPlotScale_Log10 );
        ImPlot::SetupAxisScale( ImAxis_Y1, ImPlotScale_Log10 );
        ImPlot::SetupLegend( ImPlotLocation_NorthWest );
        ImPlot::PlotLine( "memory roof", roof_x, roof, 2 );
        ImPlot::PlotScatter( "kernels", xs.data(), ys.data(), (int)xs.size() );
        if ( !sel_x.empty() ) ImPlot::PlotScatter( selected_name_.c_str(), sel_x.data(), sel_y.data(), (int)sel_x.size() );
        ImPlot::EndPlot();
    }
    attachTooltip( "Roof = measured bandwidth x arithmetic intensity.\n"
                   "Op counts are STATIC and PRE-OPTIMIZER (counted from PTX / SPIR-V),\n"
                   "so treat the absolute GFLOP/s as indicative and compare kernels\n"
                   "against each other rather than against a datasheet." );
    ImGui::TextDisabled( "%zu of %zu kernels have counted float work", xs.size(), d.stats.size() );
}

void BenchmarkWindow::renderRuntimeTab( GuiContext& ctx ) {
    if ( !liveInstrumentationSupported( ctx ) ) return;

    RuntimeData d;
    const bool  have_data = collectRuntimeData( ctx, d );

    windowToolbarBegin();
    toolbarPopover( "settings", ICON_SLIDERS, "Sampling", [&] { renderSamplingSettings( ctx, d.times ); }, ToolbarSide::Left,
                    "Record window, sampling rate, statistics window" );
    toolbarPopover( "export", ICON_DOWNLOAD, "Export", [&] { renderSamplingExport( ctx ); }, ToolbarSide::Right,
                    "Write the timings as JSON and CSV" );
    windowToolbarEnd();

    renderSamplingToggle( ctx );
    if ( d.frozen ) {
        ImGui::TextColored( Theme::warning(), "Stopped run: frozen timings (%zu iterations, %.2f s wall).",
                            stopped_.iterations, stopped_.wall_s );
        attachTooltip( "The run has ended. These are the timings copied out of the global instrumentation store\n"
                       "when it stopped; the statistics window still slices the detail plot, but the table is\n"
                       "fixed at the aggregate taken at that moment." );
    }

    if ( !have_data ) {
        (void)emptyState( ICON_CHART_SIMPLE,
                          ctx.hasSolver() ? "No timing data yet. Switch Record on and let the simulation run."
                                          : "No timing data. Start a run and switch Record on, or use the Isolated kernels tab." );
        return;
    }

    sectionHeader( "Kernels" );
    renderRuntimeSummary( ctx, d );
    renderReferenceRow( d );

    const float avail  = ImGui::GetContentRegionAvail().y;
    const float table_h = std::max( Layout::px( 160.f ), avail * 0.5f );
    renderKernelTable( d, table_h );

    renderKernelDetail( ctx, d );

    if ( d.peak_gbs > 0.0 ) {
        if ( subSectionBegin( "##bench_roofline", nullptr, "Roofline", false ) ) renderRoofline( d );
        subSectionEnd();
    }
}

namespace {

/**
 * @brief Draws the table of one isolated-benchmark result section; the body of isolatedTable().
 * @param[in] id [const char*] ImGui table id.
 * @param[in] rows [const std::vector<PHOENIX::BenchKernels::Row>&] Result rows.
 * @param[in] cold_on [bool] true to include the cold-time and percent-of-peak columns.
 * @param[in] peak_gbs [double] Measured device bandwidth in GB/s used for the percent-of-peak column.
 */
void isolatedTableBody( const char* id, const std::vector<PHOENIX::BenchKernels::Row>& rows, bool cold_on, double peak_gbs ) {
    const int ncols = cold_on ? 7 : 5;
    if ( !ImGui::BeginTable( id, ncols, ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchProp ) )
        return;
    ImGui::TableSetupColumn( "Kernel" );
    ImGui::TableSetupColumn( "Per step", ImGuiTableColumnFlags_WidthFixed, 55.f );
    ImGui::TableSetupColumn( "Hot (µs)", ImGuiTableColumnFlags_WidthFixed, 90.f );
    if ( cold_on ) ImGui::TableSetupColumn( "Cold (µs)", ImGuiTableColumnFlags_WidthFixed, 90.f );
    ImGui::TableSetupColumn( "MB/call", ImGuiTableColumnFlags_WidthFixed, 70.f );
    ImGui::TableSetupColumn( "Hot GB/s", ImGuiTableColumnFlags_WidthFixed, 90.f );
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
                ImGui::TextDisabled( "%.3f", r.cold.median_us );
                attachTooltip( "At or below the hot time, which cannot be real — the subtraction\n"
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
                ImGui::ProgressBar( frac, ImVec2( Layout::px( 45.f ), 0.f ), "" );
                ImGui::PopStyleColor();
                ImGui::SameLine();
                ImGui::Text( "%.0f%%", pct );
            }
        }
    }
    ImGui::EndTable();
}

/**
 * @brief Draws one isolated-benchmark result section as a table.
 * The columns mirror the text report so a screenshot and the exported .txt say the
 * same thing. A cold time at or below the hot time cannot be real — the eviction
 * sweep's jitter swamped the subtraction — so it is shown muted with that reason
 * rather than printed as if the kernel got faster.
 * @param[in] id [const char*] ImGui table id; must be unique within the window.
 * @param[in] title [const char*] Collapsing-header title of the section.
 * @param[in] rows [const std::vector<PHOENIX::BenchKernels::Row>&] Result rows; an empty vector draws nothing.
 * @param[in] cold_on [bool] true to include the cold-time and percent-of-peak columns.
 * @param[in] peak_gbs [double] Measured device bandwidth in GB/s used for the percent-of-peak column.
 */
void isolatedTable( const char* id, const char* title, const std::vector<PHOENIX::BenchKernels::Row>& rows,
                    bool cold_on, double peak_gbs ) {
    if ( rows.empty() ) return;
    const bool open = subSectionBegin( ( std::string( id ) + "_sec" ).c_str(), nullptr, title, true );
    if ( open ) isolatedTableBody( id, rows, cold_on, peak_gbs );
    subSectionEnd();
}

}

void BenchmarkWindow::renderIsolatedProtocol( GuiContext& ctx ) {
    auto& cfg = ctx.system().benchmark.kernels;

    (void)inlineInt( "Warmup replays", "##kb_warmup", &cfg.warmup, 0, std::numeric_limits<int>::max(), Layout::fieldSm() );
    attachTooltip( "Untimed batch replays before measuring: module/pipeline load and clock boost." );
    (void)inlineInt( "Launches per batch", "##kb_batch", &cfg.batch, 1, 4096, Layout::fieldSm() );
    attachTooltip( "Launches recorded into one plan per replay.\n"
                   "This is what amortises the backend's per-submit cost: on Vulkan a launch\n"
                   "outside a recorded plan blocks on a fence for ~100 us, comparable to the\n"
                   "kernels being measured. Larger is more accurate and slower." );
    (void)inlineInt( "Timed replays", "##kb_reps", &cfg.reps, 1, 10000, Layout::fieldSm() );
    attachTooltip( "Timed replays of the batch; the median of these is reported." );

    (void)inlineInt( "Highest sum order", "##kb_maxorder", &cfg.maxorder, 0, 32, Layout::fieldSm() );
    ImGui::SameLine();
    ImGui::TextDisabled( "(0 = the solver's own)" );
    attachTooltip( "Highest summation order to sweep. 0 = this iterator's k_max.\n"
                   "Higher sweeps past what the current --solver scheme uses, which is the point:\n"
                   "the cost curve tells you what a higher-order iterator would cost." );

    (void)toggleChip( "Cold-cache column##kb", cfg.cold, Theme::accent() );
    attachTooltip( "Also measure each kernel with L2 evicted between launches.\n"
                   "Roughly doubles the run time. Approximate and noise-limited; see the\n"
                   "noise floor reported with the results." );
    ScopedDisabled lock( !cfg.cold );
    (void)inlineInt( "Flush buffer (MB)", "##kb_flushmb", &cfg.flushmb, 0, 8192, Layout::fieldSm() );
    ImGui::SameLine();
    ImGui::TextDisabled( "(0 = 2 x L2)" );
    attachTooltip( "Size of the buffer swept to evict L2 for the cold column.\n"
                   "0 = twice the device's reported L2 cache size." );

    cfg.warmup   = std::max( 0, cfg.warmup );
    cfg.batch    = std::clamp( cfg.batch, 1, 4096 );
    cfg.reps     = std::clamp( cfg.reps, 1, 10000 );
    cfg.maxorder = std::clamp( cfg.maxorder, 0, 32 );
    cfg.flushmb  = std::clamp( cfg.flushmb, 0, 8192 );
}

void BenchmarkWindow::runIsolated( GuiContext& ctx ) {
    isolated_status_ = "measuring...";
    const auto t0    = std::chrono::steady_clock::now();
    {
        ScopedSolverPause pause( ctx.solver_ctl );
        isolated_ = PHOENIX::BenchKernels::measure( ctx.solver(), ctx.system() );
    }
    isolated_elapsed_s_   = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    isolated_has_results_ = !isolated_.step.empty();
    isolated_status_      = isolated_has_results_ ? "" : "No kernels measured, see the console for why.";
}

void BenchmarkWindow::exportIsolated( GuiContext& ctx ) {
    nfdchar_t* out = nullptr;
    if ( NFD_PickFolder( &out, nullptr ) != NFD_OKAY ) return;
    const std::string run_id = PHOENIX::BenchmarkExport::makeRunId();
    std::string       dir    = out;
    if ( !dir.empty() && dir.back() != '/' && dir.back() != '\\' ) dir += '/';
    const std::string path = dir + "kernel_bench_" + run_id + ".txt";
    std::ofstream     f( path );
    if ( f.is_open() ) {
        f << PHOENIX::BenchKernels::formatReport( isolated_, ctx.system(), run_id );
        isolated_export_status_ = "Wrote " + path;
    } else {
        isolated_export_status_ = "ERROR: cannot write " + path;
    }
    NFD_FreePath( out );
}

void BenchmarkWindow::renderIsolatedSummary( GuiContext& ctx ) {
    auto&        sys = ctx.system();
    const double hot = isolated_.hotStepTotalUs();
    ImGui::Text( "Kernels per step: %.1f \xC2\xB5s hot", hot );
    if ( isolated_.cold_available ) {
        ImGui::SameLine();
        ImGui::Text( ", %.1f \xC2\xB5s cold", isolated_.coldStepTotalUs() );
        attachTooltip( "Cold resolution +/- %.2f us", isolated_.cold_noise_floor_us );
    }
    ImGui::TextDisabled( "%d launches, %d distinct kernels, measured in %.1f s", isolated_.captured_launches,
                         isolated_.distinct_kernels, isolated_elapsed_s_ );

    const bool   frozen_view = !ctx.hasSolver() && stopped_.valid;
    const double live_wall   = PHOENIX::TimeIt::wallElapsed() > 0.0 ? PHOENIX::TimeIt::wallElapsed() : PHOENIX::TimeIt::totalRuntime();
    const double wall_s      = frozen_view ? stopped_.wall_s : live_wall;
    const size_t total_it    = (size_t)sys.iteration;
    const size_t start_it    = PHOENIX::TimeIt::wallStartIter();
    const size_t iters       = frozen_view ? stopped_.iterations : ( total_it > start_it ? total_it - start_it : total_it );
    const double step_us     = ( wall_s > 0.0 && iters > 0 ) ? wall_s * 1.0e6 / double( iters ) : 0.0;
    if ( step_us <= 0.0 ) return;
    const bool sane = hot < step_us;
    ImGui::TextColored( sane ? Theme::success() : Theme::danger(),
                        "The run's step takes %.1f \xC2\xB5s: kernels are %.0f%% of it%s", step_us, hot / step_us * 100.0,
                        sane ? "" : " (impossible, measurement suspect)" );
    attachTooltip( "The kernel total must come in below the real per-step wall time: a step\n"
                   "also does host work, parameter uploads and submission that this mode\n"
                   "deliberately excludes.\n\n"
                   "The gap is what the run spends OUTSIDE its kernels, the number to attack\n"
                   "if the kernels are already near the bandwidth roof." );
}

void BenchmarkWindow::renderSweepPlot( GuiContext& ctx ) const {
    std::vector<double> xs, ys;
    xs.reserve( isolated_.sweep.size() );
    ys.reserve( isolated_.sweep.size() );
    for ( size_t i = 0; i < isolated_.sweep.size(); ++i ) {
        xs.push_back( double( i + 1 ) );
        ys.push_back( isolated_.sweep[i].hot.median_us );
    }
    if ( ImPlot::BeginPlot( "##kb_sweep_plot", ImVec2( -1.f, Layout::px( 180.f ) ) ) ) {
        ImPlot::SetupAxes( "Summation order (K terms folded)", axisLabel( "Hot time per launch", "\xC2\xB5s" ).c_str() );
        ImPlot::PlotLine( "sum kernel", xs.data(), ys.data(), (int)xs.size() );
        if ( isolated_.iterator_sum_order > 0 ) {
            const double mx[1] = { double( isolated_.iterator_sum_order ) };
            const size_t idx   = size_t( isolated_.iterator_sum_order - 1 );
            if ( idx < ys.size() ) {
                const double my[1] = { ys[idx] };
                ImPlot::PlotScatter( ctx.system().iterator.c_str(), mx, my, 1 );
            }
        }
        ImPlot::EndPlot();
    }
    attachTooltip( "Cost of the summation kernel as a function of how many K terms it folds.\n"
                   "The marked point is what the current --solver scheme actually uses; the rest of\n"
                   "the curve is what a different-order iterator would cost per sum." );
}

void BenchmarkWindow::renderIsolatedTab( GuiContext& ctx ) {
    windowToolbarBegin();
    {
        ScopedDisabled lock( !ctx.hasSolver() );
        if ( headerAction( "kb_run", ICON_PLAY, "Run", "Pauses the simulation, measures every kernel on its own, then resumes.\nTakes a few seconds; longer with the cold-cache column on." ) &&
             ctx.hasSolver() )
            runIsolated( ctx );
    }
    toolbarPopover( "protocol", ICON_SLIDERS, "Protocol", [&] { renderIsolatedProtocol( ctx ); }, ToolbarSide::Left,
                    "Warmup, batch size, replays, sweep and cold-cache options" );
    if ( isolated_has_results_ && headerAction( "kb_export", ICON_DOWNLOAD, "", "Export report" ) )
        exportIsolated( ctx );
    windowToolbarEnd();

    ImGui::TextDisabled( "Each kernel is timed alone, in batches, so the numbers carry no measurement overhead." );
    attachTooltip( "The same measurement `--benchmark kernels` performs, run here against the\n"
                   "live solver. Launches are batched into one plan and the total divided, so\n"
                   "no timing events or timestamp queries are involved and the numbers carry\n"
                   "no observer overhead on either backend.\n\n"
                   "Running this PAUSES the simulation for the duration, advances it by one\n"
                   "step (used to learn which kernels this configuration launches), and\n"
                   "re-records the execution plan afterwards. The physics is not disturbed\n"
                   "beyond that single step." );
    if ( !isolated_status_.empty() ) ImGui::TextDisabled( "%s", isolated_status_.c_str() );
    if ( !isolated_export_status_.empty() ) ImGui::TextDisabled( "%s", isolated_export_status_.c_str() );

    if ( !isolated_has_results_ ) {
        (void)emptyState( ICON_CHART_SIMPLE,
                          ctx.hasSolver() ? "No results yet. Run the isolated benchmark: the simulation pauses for a few seconds while each kernel is measured."
                                          : "No results. Start a run first: the benchmark measures the kernels of the running solver." );
        return;
    }

    sectionHeader( "Per step" );
    renderIsolatedSummary( ctx );

    const bool cold_on = isolated_.cold_available;
    isolatedTable( "##kb_step", "Step kernels", isolated_.step, cold_on, isolated_.peak_gbs );
    isolatedTable( "##kb_sweep", "Summation order sweep", isolated_.sweep, cold_on, isolated_.peak_gbs );
    isolatedTable( "##kb_reduce", "Reductions", isolated_.reduce, cold_on, isolated_.peak_gbs );

    if ( isolated_.sweep.size() > 1 ) {
        if ( subSectionBegin( "##kb_sweep_plot", nullptr, "Summation cost vs order", false ) ) renderSweepPlot( ctx );
        subSectionEnd();
    }

    if ( isolated_.peak_gbs > 0.0 ) ImGui::TextDisabled( "Device bandwidth (measured): %.0f GB/s", isolated_.peak_gbs );
    ImGui::TextDisabled( "FFT is not measured: its interface takes no stream, so it cannot be batched." );
}

}

#endif
