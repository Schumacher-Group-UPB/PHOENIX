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

// Aggregated per-kernel statistics (mean/min/max/total over all samples).
struct KernelStats {
    std::string name;
    long long   calls     = 0;
    double      mean_us   = 0.0;
    double      min_us    = 0.0;
    double      max_us    = 0.0;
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

// Collect run metadata from the solver system + compile-time macros.
Metadata collectMetadata( const SystemParameters& system );

// Aggregate the TimeIt instrumentation into per-kernel stats.
// Skips the "Main-Loop" outer timer (not a kernel), matching the benchmark window.
std::vector<KernelStats> aggregateKernels();

// Timestamp-based run id, e.g. "20260806_120000" (one file per run).
std::string makeRunId();

// Write the JSON document (stable key order) to `path`.
bool exportToJson( const std::string& path, const Metadata& meta, const std::vector<KernelStats>& kernels );

// Write the flat CSV (one row per kernel) to `path`.
bool exportToCsv( const std::string& path, const std::vector<KernelStats>& kernels );

// Convenience: collect metadata + aggregates from the system and write
// benchmark_<run_id>.{json,csv} into `dir`. Returns the run id on success,
// empty string on failure.
std::string exportRun( const SystemParameters& system, const std::string& dir );

} // namespace PHOENIX::BenchmarkExport
