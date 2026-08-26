#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace PHOENIX {
class SystemParameters;
}

// File export for the Benchmarking tool: JSON (metadata + kernel aggregates,
// stable keys for diffing) + a flat CSV alongside for spreadsheet users.
// Aggregates only — no per-iteration series. The logic lives here (not in the
// GUI) so headless --benchmark runs can reuse it.
namespace PHOENIX::BenchmarkExport {

// CSV field escaping: fields containing separators/quotes/newlines are
// double-quoted (RFC-4180 style). Shared by the export writers and the harness
// summary CSV.
inline std::string csvEscape( const std::string& s ) {
    if ( s.find( ',' ) == std::string::npos && s.find( '"' ) == std::string::npos &&
         s.find( '\n' ) == std::string::npos )
        return s;
    std::string out = "\"";
    for ( char c : s ) {
        if ( c == '"' ) out += '"';
        out += c;
    }
    out += '"';
    return out;
}

// Aggregated per-kernel statistics (mean/median/min/max/std/total over all samples).
struct KernelStats {
    std::string name;
    long long   calls     = 0;
    double      mean_us   = 0.0;
    double      median_us = 0.0;
    double      min_us    = 0.0;
    double      max_us    = 0.0;
    double      std_us    = 0.0;
    double      total_us  = 0.0;

    // ---- cost model (KernelCostStore), per call ----
    //
    // Filled from the launch-time traffic accounting and the compile's static
    // op counts. Zero when the kernel never ran under an active benchmark, so
    // consumers must treat 0 as "unknown" rather than "free".
    std::uint64_t read_bytes  = 0;
    std::uint64_t write_bytes = 0;
    std::uint64_t loads       = 0;
    std::uint64_t stores      = 0;
    std::uint64_t fp_ops      = 0;   // PER THREAD
    std::uint64_t elements    = 0;   // threads dispatched
    std::uint32_t launches_per_step = 0;

    std::uint64_t bytes() const { return read_bytes + write_bytes; }

    // Bandwidth this kernel actually achieved: compulsory bytes over measured
    // mean time. Since the byte figure is a floor on real traffic, this is a
    // floor on the real bandwidth too.
    double achievedGBs() const {
        return mean_us > 0.0 ? double( bytes() ) / ( mean_us * 1e-6 ) / 1.0e9 : 0.0;
    }

    // Total float ops for one call: the static per-thread count times the
    // threads that ran.
    double flopsPerCall() const {
        return double( fp_ops ) * double( elements );
    }

    // Arithmetic intensity in ops per byte — the x axis of a roofline plot.
    double intensity() const {
        return bytes() > 0 ? flopsPerCall() / double( bytes() ) : 0.0;
    }

    // Achieved compute rate in GFLOP/s — the y axis.
    double achievedGFlops() const {
        return mean_us > 0.0 ? flopsPerCall() / ( mean_us * 1e-6 ) / 1.0e9 : 0.0;
    }
};

// The whole-step roofline, derived from the per-kernel stats plus the measured
// device bandwidth. Every field is 0 when it could not be determined.
struct Roofline {
    double        peak_gbs = 0.0;        // measured achievable bandwidth
    std::uint64_t bytes_per_step = 0;    // sum over kernels of bytes x calls/step
    double        step_us = 0.0;         // summed kernel time for one step
    double        theoretical_it_s = 0.0;// bytes_per_step at peak_gbs
    double        measured_it_s = 0.0;   // from step_us
    double        efficiency = 0.0;      // measured / theoretical, 0..1
};

// Builds the step roofline from an aggregated stats set.
//
// `measured_it_s` is supplied by the caller rather than derived here: the only
// timer this code can see is "Main-Loop", which wraps a whole OUTPUT INTERVAL
// (hundreds of solver steps plus the display sync), so reading it as a step
// time understated the rate by two to three orders of magnitude. The rate the
// user is shown is iterations / cumulative wall, and that is what belongs here.
Roofline computeRoofline( const std::vector<KernelStats>& stats, double measured_it_s );

// Run metadata written into the JSON header.
struct Metadata {
    std::string git_commit;
    std::string precision;        // "fp32" | "fp64"
    std::string iterator;         // solver name, e.g. "rk4"
    std::string gpu_name;
    std::string timestamp;        // ISO 8601 UTC
    std::string phoenix_version;
    int         N_c = 0;
    int         N_r = 0;
    // Solver iterations per second: iterations / cumulative wall, the same
    // definition the control window and printCMD use. Carried here because the
    // exporters have the metadata but not the SystemParameters.
    double      measured_it_s = 0.0;
};

// How to reduce the TimeIt instrumentation into stats.
struct AggregateOptions {
    std::string filter;      // kernel-name glob, case-insensitive, '*' and '?' ("" = all)
    int         warmup = 0;  // discard the first N samples per kernel
    int         max_samples = 0; // keep only the last max_samples samples (0 = all remaining)
};

// Collect run metadata from the solver system + compile-time macros.
Metadata collectMetadata( const SystemParameters& system );

// Aggregate the TimeIt instrumentation into per-kernel stats honoring the
// options (filter / warmup / window). Skips the "Main-Loop" outer timer (not a
// kernel), matching the benchmark window.
std::vector<KernelStats> aggregateKernels( const AggregateOptions& opts = {} );

// Timestamp-based run id, e.g. "20260806_120000" (one file per run).
std::string makeRunId();

// Write the JSON document (stable key order) to `path`.
bool exportToJson( const std::string& path, const Metadata& meta, const std::vector<KernelStats>& kernels );

// Write the flat CSV (one row per kernel) to `path`.
bool exportToCsv( const std::string& path, const std::vector<KernelStats>& kernels );

// Write the per-sample capture-window series (kernel,sample,time_us — one row
// per recorded sample) to `path`, honoring the export filter ("" = all kernels).
// This is the raw data behind the aggregates, for offline/regression analysis.
bool exportSeriesCsv( const std::string& path, const std::string& filter = "" );

// Convenience: collect metadata + aggregates from the system (honoring
// system.benchmark's filter/warmup) and write benchmark_<run_id>.json, .csv and
// _series.csv into `dir`. Returns the run id on success, empty on failure.
std::string exportRun( const SystemParameters& system, const std::string& dir );

// Human-readable aligned summary table (used by --benchmark verbose).
std::string textSummary( const Metadata& meta, const std::vector<KernelStats>& kernels );

} // namespace PHOENIX::BenchmarkExport
