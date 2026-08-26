#ifdef SFML_RENDER

#include "gui/windows/benchmark_window.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "imgui.h"
#include "implot.h"
#include "nfd.h"
#include "misc/benchmark_export.hpp"
#include "misc/kernel_cost.hpp"
#include "misc/timeit.hpp"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/solver_control.hpp"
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
    // ---- cost model ----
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

    auto& sys = ctx.solver.system;
    // Thread-safe copy of the solver-thread-written instrumentation store.
    const auto all_times = PHOENIX::TimeIt::snapshot();

    ImGui::SetNextWindowSize( ImVec2( 760, 620 ), ImGuiCond_FirstUseEver );
    if ( !ImGui::Begin( "Benchmarking##bench", &open ) ) {
        ImGui::End();
        return;
    }

    // ---- Control bar ----
    bool& bench_on = sys.benchmark.enabled;
    if ( ImGui::Checkbox( "Enable##bench_toggle", &bench_on ) ) {
        // The solver thread reads sys.benchmark.* every step — park it around
        // the write; clear() is itself mutex-guarded.
        ScopedSolverPause pause( ctx.solver_ctl );
        PHOENIX::TimeIt::clear(); // flush stale data on toggle
    }
    ImGui::SameLine();
    {
        const bool cache_full = bench_on && !sys.benchmarkingActive() &&
                                PHOENIX::TimeIt::memoryBytes() >= sys.benchmark.maxSpaceBytes();
        ImGui::TextDisabled( sys.benchmarkingActive() ? "recording  (one sync/step)"
                            : cache_full            ? "cache full — recording stopped"
                            : bench_on              ? "outside record window"
                                                    : "off  (no overhead)" );
    }
    ImGui::SameLine();
    if ( ImGui::Button( "Export JSON+CSV..." ) ) {
        nfdchar_t* out = nullptr;
        if ( NFD_PickFolder( &out, nullptr ) == NFD_OKAY ) {
            const auto run_id = PHOENIX::BenchmarkExport::exportRun( ctx.solver.system, out );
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

    // ---- Record window (same backend config the CLI parses) ----
    double w_from = (double)sys.benchmark.from, w_to = (double)sys.benchmark.to;
    ImGui::Text( "Record window [ps]" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 90.f );
    if ( ImGui::InputDouble( "##bench_from", &w_from, 0.0, 0.0, "%.3g" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.benchmark.from = (PHOENIX::Type::real)w_from;
    }
    ImGui::SameLine();
    ImGui::TextUnformatted( "to" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 90.f );
    if ( ImGui::InputDouble( "##bench_to", &w_to, 0.0, 0.0, "%.3g" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.benchmark.to = (PHOENIX::Type::real)w_to;
    }
    ImGui::SameLine();
    ImGui::TextDisabled( "0 = t_end" );
    attachTooltip( "Only records timing between these simulation times (in ps).\nChanging this affects future recording only." );

    // ---- Filters / limits (above the table) ----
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

    ImGui::SameLine();
    ImGui::Text( "Max cache [MB]:" );
    ImGui::SameLine();
    double max_mb = sys.benchmark.maxSpaceBytes() / ( 1024.0 * 1024.0 );
    ImGui::SetNextItemWidth( 90.f );
    if ( ImGui::InputDouble( "##bench_max_space", &max_mb, 0.0, 0.0, "%.0f" ) ) {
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
    ImGui::Separator();

    // ---- Aggregate (backend) ----
    if ( all_times.empty() ) {
        ImGui::TextDisabled( "No timing data yet — start the simulation with benchmarking enabled." );
        ImGui::End();
        return;
    }

    PHOENIX::BenchmarkExport::AggregateOptions opts;
    opts.warmup      = sys.benchmark.warmup;
    opts.max_samples = hist_window_;
    auto stats = PHOENIX::BenchmarkExport::aggregateKernels( opts ); // unfiltered for display

    if ( stats.empty() ) {
        ImGui::TextDisabled( "No kernel timing data yet." );
        ImGui::End();
        return;
    }

    double total_mean = 0.0;
    for ( const auto& s : stats ) total_mean += s.mean_us;

    // The measured device bandwidth and the whole-step roofline, from the same
    // aggregate the table shows — so the header and the rows can never disagree.
    const double peak_gbs = PHOENIX::KernelCostStore::peakBandwidthGBs();
    // Same definition the control window shows, so the two panels agree.
    const double wall_s = PHOENIX::TimeIt::totalRuntime();
    const double run_it_s = wall_s > 0.0 ? double( sys.iteration ) / wall_s : 0.0;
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

    // ---- KPI strip ----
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
                                 total_mean, cur_step, PHOENIX::TimeIt::totalRuntime(), calls_total );
        if ( sys.benchmark.warmup > 0 )
            std::snprintf( kpi + len, sizeof( kpi ) - len, "   (warmup %d skipped)", sys.benchmark.warmup );
        ImGui::TextUnformatted( kpi );

        // ---- roofline strip ----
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
        const double used_mb = PHOENIX::TimeIt::memoryBytes() / ( 1024.0 * 1024.0 );
        const double max_mb  = sys.benchmark.maxSpaceBytes() / ( 1024.0 * 1024.0 );
        char cache[128];
        std::snprintf( cache, sizeof( cache ), "benchmark cache: %.1f MB / %.1f MB", used_mb, max_mb );
        ImGui::TextDisabled( "%s", cache );
    }

    // ---- Reference bar + grouping toggle ----
    if ( !has_reference_ ) {
        if ( ImGui::Button( "Set reference##bench_ref" ) ) {
            reference_.clear();
            for ( const auto& s : stats ) {
                reference_[s.name] = s.mean_us;
                reference_gbs_[s.name] = s.achievedGBs();
            }
            has_reference_ = true;
        }
        attachTooltip( "Captures the current per-kernel means; the table then shows a delta vs. this baseline." );
    } else {
        ImGui::TextColored( ImVec4( 0.6f, 0.8f, 0.6f, 1.f ), "Reference set" );
        ImGui::SameLine();
        if ( ImGui::Button( "Clear reference##bench_ref" ) ) {
            reference_.clear();
            has_reference_ = false;
        }
    }
    ImGui::SameLine();
    ImGui::Checkbox( "Group by stage##bench_group", &grouped_ );

    ImGui::Separator();

    // ---- Kernel table (sortable via its own header row, above the data) ----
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
                ImGui::TextColored( ImVec4( 0.6f, 0.7f, 1.f, 1.f ), "%s   (%d kernels, %.1f us/step)",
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
                    const ImVec4 col = frac > 0.7f   ? ImVec4( 0.35f, 0.8f, 0.4f, 1.f )
                                       : frac > 0.4f ? ImVec4( 0.9f, 0.75f, 0.3f, 1.f )
                                                     : ImVec4( 0.9f, 0.45f, 0.4f, 1.f );
                    ImGui::PushStyleColor( ImGuiCol_PlotHistogram, col );
                    ImGui::ProgressBar( frac, ImVec2( 60.f, 0.f ), "" );
                    ImGui::PopStyleColor();
                    ImGui::SameLine();
                    ImGui::Text( "%.0f%%", r.pct_peak );
                }
            }
            if ( has_reference_ && ImGui::TableSetColumnIndex( 12 ) ) {
                if ( r.has_delta ) {
                    ImVec4 col = r.delta_pct <= 0.0 ? ImVec4( 0.4f, 0.85f, 0.4f, 1.f ) : ImVec4( 0.9f, 0.4f, 0.4f, 1.f );
                    ImGui::TextColored( col, "%+.1f%%", r.delta_pct );
                } else {
                    ImGui::TextDisabled( "-" );
                }
            }
        }
        ImGui::EndTable();
    }

    ImGui::Separator();

    // ---- Detail: histogram / trend of the selected kernel ----
    if ( selected_name_.empty() ) {
        ImGui::TextDisabled( "Select a kernel to inspect its distribution and trend." );
    } else {
        ImGui::Text( "Detail: %s", selected_name_.c_str() );
        ImGui::SameLine();
        const char* mode_label = ( detail_mode_ == DetailMode::Histogram ) ? "Histogram" : "Trend";
        ImGui::SetNextItemWidth( 140.f );
        if ( ImGui::BeginCombo( "##bench_mode", mode_label ) ) {
            if ( ImGui::Selectable( "Histogram", detail_mode_ == DetailMode::Histogram ) )
                detail_mode_ = DetailMode::Histogram;
            if ( ImGui::Selectable( "Trend", detail_mode_ == DetailMode::Trend ) )
                detail_mode_ = DetailMode::Trend;
            ImGui::EndCombo();
        }
        attachTooltip( "Histogram: distribution of the windowed samples.\n"
                       "Trend: rolling mean with min/max envelope — shows drift over the run." );

        auto it = all_times.find( selected_name_ );
        if ( it != all_times.end() && !it->second.empty() ) {
            const auto& raw = it->second;
            const int total = (int)raw.size();
            int start = std::min( sys.benchmark.warmup, total );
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

    // ---- roofline ----------------------------------------------------- //
    //
    // Each kernel as a point: arithmetic intensity against the compute rate it
    // achieved, with the memory-bandwidth roof drawn through it. A point ON the
    // roof is bandwidth-bound and already finished; a point well BELOW it is
    // leaving something on the table and is where optimisation effort pays.
    if ( peak_gbs > 0.0 && ImGui::CollapsingHeader( "Roofline" ) ) {
        std::vector<double> xs, ys;
        xs.reserve( rows.size() );
        ys.reserve( rows.size() );
        double x_min = 1e30, x_max = 1e-30, y_max = 1e-30;
        for ( const auto& st : stats ) {
            const double x = st.intensity();
            const double y = st.achievedGFlops();
            // A kernel with no counted float ops (a pure copy, a halo shuffle)
            // has no place on a log-log compute plot — it would sit at x=0.
            if ( x <= 0.0 || y <= 0.0 ) continue;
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
                // PlotScatter draws markers by default. (SetNextMarkerStyle was
                // obsoleted in ImPlot v1.0 in favour of ImPlotSpec; the default
                // is what we wanted anyway.)
                ImPlot::PlotScatter( "kernels", xs.data(), ys.data(), (int)xs.size() );
                ImPlot::EndPlot();
            }
            attachTooltip( "Roof = measured bandwidth x arithmetic intensity.\n"
                           "Op counts are STATIC and PRE-OPTIMIZER (counted from PTX / SPIR-V),\n"
                           "so treat the absolute GFLOP/s as indicative and compare kernels\n"
                           "against each other rather than against a datasheet." );
            ImGui::SameLine();
            ImGui::TextDisabled( "(%zu of %zu kernels have counted float work)", xs.size(), stats.size() );
        }
    }

    ImGui::End();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
