#pragma once

#include <string>
#include <vector>

namespace PHOENIX {
class SystemParameters;
}

// File export for the Benchmarking tool: JSON (metadata + kernel aggregates,
// stable keys for B2 diffing) + a flat CSV alongside for spreadsheet users.
// Decisions D9-D12. Aggregates only — no per-iteration series (D10).
// The logic lives here (not in the GUI) so headless --benchmark runs can reuse it.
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
};

// Run metadata written into the JSON header (decision D12).
struct Metadata {
    std::string git_commit;
    std::string precision;        // "fp32" | "fp64"
    std::string iterator;         // solver name, e.g. "rk4"
    std::string gpu_name;
    std::string timestamp;        // ISO 8601 UTC
    std::string phoenix_version;
    int         N_c = 0;
    int         N_r = 0;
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
