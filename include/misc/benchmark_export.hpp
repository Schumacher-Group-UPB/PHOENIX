#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace PHOENIX {
class SystemParameters;
}

/**
 * @file benchmark_export.hpp
 * @brief File export for the Benchmarking tool.
 *
 * Writes JSON (metadata + kernel aggregates, stable key order for diffing) plus
 * a flat CSV alongside for spreadsheet users. Aggregates only — no
 * per-iteration series. The logic lives here (not in the GUI) so headless
 * --benchmark runs can reuse it.
 */
namespace PHOENIX::BenchmarkExport {

/**
 * @brief CSV field escaping.
 *
 * Fields containing separators/quotes/newlines are double-quoted (RFC-4180
 * style). Shared by the export writers and the harness summary CSV.
 */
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

/**
 * @brief Aggregated per-kernel statistics.
 *
 * Mean/median/min/max/std/total over the sampled calls, plus the cost model
 * fields needed to derive achieved bandwidth and arithmetic intensity.
 */
struct KernelStats {
    std::string name;          ///< Kernel label used as the aggregation key.
    long long   calls     = 0; ///< Samples aggregated into this row.
    double      mean_us   = 0.0; ///< Mean per-call time (us).
    double      median_us = 0.0; ///< Median per-call time (us).
    double      min_us    = 0.0; ///< Minimum per-call time (us).
    double      max_us    = 0.0; ///< Maximum per-call time (us).
    double      std_us    = 0.0; ///< Standard deviation of per-call time (us).
    double      total_us  = 0.0; ///< Summed per-call time (us).

    // ---- cost model (KernelCostStore), per call ----
    //
    // Filled from the launch-time traffic accounting and the compile's static
    // op counts. Zero when the kernel never ran under an active benchmark, so
    // consumers must treat 0 as "unknown" rather than "free".
    std::uint64_t read_bytes  = 0; ///< Compulsory read traffic per call.
    std::uint64_t write_bytes = 0; ///< Compulsory write traffic per call.
    std::uint64_t loads       = 0; ///< Static loads per thread.
    std::uint64_t stores      = 0; ///< Static stores per thread.
    std::uint64_t fp_ops      = 0; ///< Per thread.
    std::uint64_t elements    = 0; ///< Threads dispatched.
    std::uint32_t launches_per_step = 0; ///< Calls of this kernel per solver step.

    /** @brief Compulsory bytes moved by one call (read + write). */
    std::uint64_t bytes() const { return read_bytes + write_bytes; }

    /**
     * @brief Bandwidth this kernel actually achieved.
     *
     * Compulsory bytes over measured mean time. Since the byte figure is a
     * floor on real traffic, this is a floor on the real bandwidth too.
     */
    double achievedGBs() const {
        return mean_us > 0.0 ? double( bytes() ) / ( mean_us * 1e-6 ) / 1.0e9 : 0.0;
    }

    /** @brief Total float ops for one call: static per-thread count times threads run. */
    double flopsPerCall() const {
        return double( fp_ops ) * double( elements );
    }

    /** @brief Arithmetic intensity in ops per byte — the x axis of a roofline plot. */
    double intensity() const {
        return bytes() > 0 ? flopsPerCall() / double( bytes() ) : 0.0;
    }

    /** @brief Achieved compute rate in GFLOP/s — the y axis of a roofline plot. */
    double achievedGFlops() const {
        return mean_us > 0.0 ? flopsPerCall() / ( mean_us * 1e-6 ) / 1.0e9 : 0.0;
    }
};

/**
 * @brief The whole-step roofline.
 *
 * Derived from the per-kernel stats plus the device bandwidth recorded by the
 * probe. `peak_gbs` is the MEASURED copy bandwidth, or an explicit
 * `--benchmark peak` override (a datasheet figure); it is never the datasheet
 * number the device report prints. Every field is 0 when it could not be
 * determined.
 */
struct Roofline {
    double        peak_gbs = 0.0;        ///< Measured (or overridden) achievable bandwidth.
    std::uint64_t bytes_per_step = 0;    ///< Sum over kernels of bytes x calls/step.
    double        step_us = 0.0;         ///< Summed kernel time for one step.
    double        theoretical_it_s = 0.0;///< bytes_per_step at peak_gbs.
    double        measured_it_s = 0.0;   ///< From the caller's wall-time rate.
    double        efficiency = 0.0;      ///< measured / theoretical, 0..1.
};

/**
 * @brief Builds the step roofline from an aggregated stats set.
 *
 * @p measured_it_s is supplied by the caller rather than derived here: the only
 * timer this code can see is "Main-Loop", which wraps a whole OUTPUT INTERVAL
 * (hundreds of solver steps plus the display sync), so reading it as a step
 * time would understate the rate by two to three orders of magnitude. The rate the
 * user is shown is steady iterations / steady wall, and that is what belongs here.
 *
 * @param stats          per-kernel aggregates.
 * @param measured_it_s  solver iterations per second as measured by the caller.
 * @return the assembled roofline; fields are 0 when unavailable.
 */
Roofline computeRoofline( const std::vector<KernelStats>& stats, double measured_it_s );

/** @brief Run metadata written into the JSON header. */
struct Metadata {
    std::string git_commit;      ///< Build's git commit, when known.
    std::string precision;        ///< "fp32" | "fp64".
    std::string iterator;         ///< Solver name, e.g. "rk4".
    std::string gpu_name;         ///< Name of the device the run used.
    std::string timestamp;        ///< ISO 8601 UTC.
    std::string phoenix_version;  ///< PHOENIX version string.
    int         N_c = 0;          ///< Grid width.
    int         N_r = 0;          ///< Grid height.
    /**
     * @brief Solver iterations per second over the steady-state window.
     *
     * iterations / steady wall elapsed (the first output step, i.e. first-use
     * JIT compilation + warm-up, is excluded and reported separately as
     * @ref preparation_s). Carried here because the exporters have the metadata
     * but not the SystemParameters.
     */
    double      measured_it_s = 0.0;
    /** @brief One-time preparation cost excluded from @ref measured_it_s, in seconds. */
    double      preparation_s = 0.0;
    /**
     * @brief True when the roofline's bandwidth is an explicit `--benchmark peak`
     *        (datasheet/override) rather than the startup measured copy probe.
     *
     * Exports label the `%measured_peak` column's basis with this, so a datasheet
     * score is never mistaken for a measurement on this machine.
     */
    bool        peak_is_override = false;
};

/** @brief How to reduce the TimeIt instrumentation into stats. */
struct AggregateOptions {
    std::string filter;          ///< Kernel-name glob, case-insensitive, '*' and '?' ("" = all).
    /**
     * @brief Discard the first N samples per kernel.
     *
     * The LAST sample is always kept: a short run whose sample count is below
     * @p warmup still produces a one-sample breakdown instead of dropping the
     * kernel entirely.
     */
    int         warmup = 0;
    int         max_samples = 0; ///< Keep only the last N samples (0 = all remaining).
};

/** @brief Collect run metadata from the solver system + compile-time macros. */
Metadata collectMetadata( const SystemParameters& system );

/**
 * @brief Aggregate the TimeIt instrumentation into per-kernel stats.
 *
 * Honors the options (filter / warmup / window) and skips the "Main-Loop" outer
 * timer (not a kernel), matching the benchmark window.
 *
 * @param opts  reduction options; defaults aggregate everything.
 * @return one KernelStats row per surviving kernel.
 */
std::vector<KernelStats> aggregateKernels( const AggregateOptions& opts = {} );

/** @brief Timestamp-based run id, e.g. "20260806_120000" (one file per run). */
std::string makeRunId();

/**
 * @brief Write the JSON document (stable key order) to @p path.
 * @return false when the file could not be opened/written.
 */
bool exportToJson( const std::string& path, const Metadata& meta, const std::vector<KernelStats>& kernels );

/**
 * @brief Write the flat CSV (one row per kernel) to @p path.
 * @return false when the file could not be opened/written.
 */
bool exportToCsv( const std::string& path, const std::vector<KernelStats>& kernels );

/**
 * @brief Write the per-sample capture-window series to @p path.
 *
 * Columns are kernel,sample,time_us — one row per recorded sample — honoring the
 * export filter ("" = all kernels). This is the raw data behind the aggregates,
 * for offline/regression analysis.
 *
 * @return false when the file could not be opened/written.
 */
bool exportSeriesCsv( const std::string& path, const std::string& filter = "" );

/**
 * @brief Collect metadata + aggregates and write the full benchmark export set.
 *
 * Honors system.benchmark's filter/warmup and writes benchmark_<run_id>.json,
 * .csv and _series.csv into @p dir.
 *
 * @return the run id on success, empty on failure.
 */
std::string exportRun( const SystemParameters& system, const std::string& dir );

/** @brief Human-readable aligned summary table (used by --benchmark verbose). */
std::string textSummary( const Metadata& meta, const std::vector<KernelStats>& kernels );

} // namespace PHOENIX::BenchmarkExport
