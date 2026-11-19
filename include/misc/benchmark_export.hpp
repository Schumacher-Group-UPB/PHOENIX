#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace PHOENIX {
class SystemParameters;
}

/**
 * @file benchmark_export.hpp
 * @brief File export for the benchmarking tool.
 *
 * Writes JSON (metadata plus kernel aggregates, stable key order for diffing) and a flat CSV.
 * Aggregates only; headless --benchmark runs reuse it.
 */
namespace PHOENIX::BenchmarkExport {

/**
 * @brief Quotes a CSV field when it contains a separator, quote or newline.
 * @param[in] s [const std::string&] Raw field text.
 * @return [std::string] The field unchanged, or wrapped in double quotes with embedded quotes doubled.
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
 * @brief Aggregated per-kernel statistics for the sampled calls.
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

    std::uint64_t read_bytes  = 0; ///< Cost-model fields (KernelCostStore), per call. @note Zero means unknown (the kernel never ran under an active benchmark), not free.
    std::uint64_t write_bytes = 0; ///< Compulsory write traffic per call.
    std::uint64_t loads       = 0; ///< Static loads per thread.
    std::uint64_t stores      = 0; ///< Static stores per thread.
    std::uint64_t fp_ops      = 0; ///< Per thread.
    std::uint64_t elements    = 0; ///< Threads dispatched.
    std::uint32_t launches_per_step = 0; ///< Calls of this kernel per solver step.

    /**
     * @brief Compulsory bytes moved by one call (read + write).
     * @return [std::uint64_t] Sum of read_bytes and write_bytes; 0 when the cost is unknown.
     */
    std::uint64_t bytes() const { return read_bytes + write_bytes; }

    /**
     * @brief Bandwidth this kernel actually achieved.
     * @return [double] Compulsory bytes over measured mean time; a floor on the real bandwidth, since the
     * byte figure is itself a floor on real traffic.
     */
    double achievedGBs() const {
        return mean_us > 0.0 ? double( bytes() ) / ( mean_us * 1e-6 ) / 1.0e9 : 0.0;
    }

    /**
     * @brief Total float ops for one call: static per-thread count times threads run.
     * @return [double] Floating-point operations per call; 0 when the cost is unknown.
     */
    double flopsPerCall() const {
        return double( fp_ops ) * double( elements );
    }

    /**
     * @brief Arithmetic intensity in ops per byte — the x axis of a roofline plot.
     * @return [double] flopsPerCall() divided by bytes(); 0 when bytes() is 0.
     */
    double intensity() const {
        return bytes() > 0 ? flopsPerCall() / double( bytes() ) : 0.0;
    }

    /**
     * @brief Achieved compute rate in GFLOP/s — the y axis of a roofline plot.
     * @return [double] flopsPerCall() over the mean call time; 0 when mean_us is 0.
     */
    double achievedGFlops() const {
        return mean_us > 0.0 ? flopsPerCall() / ( mean_us * 1e-6 ) / 1.0e9 : 0.0;
    }
};

/**
 * @brief The whole-step roofline.
 * @note `peak_gbs` is the measured copy bandwidth or an explicit `--benchmark peak` override,
 * never the datasheet number the device report prints. Every field is 0 when undetermined.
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
 * @param[in] stats [const std::vector<KernelStats>&] Per-kernel aggregates.
 * @param[in] measured_it_s [double] Solver iterations per second as measured by the caller. The only timer
 * visible here wraps a whole output interval, so a step rate cannot be derived from it.
 * @return [Roofline] The assembled roofline; fields are 0 when unavailable.
 */
Roofline computeRoofline( const std::vector<KernelStats>& stats, double measured_it_s );

/**
 * @brief Run metadata written into the JSON header.
 */
struct Metadata {
    std::string git_commit;      ///< Build's git commit, when known.
    std::string precision;        ///< "fp32" | "fp64".
    std::string iterator;         ///< Solver name, e.g. "rk4".
    std::string gpu_name;         ///< Name of the device the run used.
    std::string timestamp;        ///< ISO 8601 UTC.
    std::string phoenix_version;  ///< PHOENIX version string.
    int         N_c = 0;          ///< Grid width.
    int         N_r = 0;          ///< Grid height.
    double      measured_it_s = 0.0; ///< Solver iterations per second over the steady-state window. @note The first output step, i.e. first-use JIT compile plus warm-up, is excluded and reported as @ref preparation_s.
    double      preparation_s = 0.0; ///< One-time preparation cost excluded from @ref measured_it_s, in seconds.
    bool        peak_is_override = false; ///< True when the roofline's bandwidth is a `--benchmark peak` override, not a measurement.
};

/**
 * @brief How to reduce the TimeIt instrumentation into stats.
 */
struct AggregateOptions {
    std::string filter; ///< Kernel-name glob, case-insensitive, '*' and '?' ("" = all).
    int         warmup = 0; ///< Samples to discard per kernel. @note The last sample is always kept, so a run shorter than the warmup still yields a one-sample breakdown instead of dropping the kernel.
    int         max_samples = 0; ///< Keep only the last N samples (0 = all remaining).
};

/**
 * @brief Collect run metadata from the solver system + compile-time macros.
 * A driver that steps the solver without the wall timer falls back to the total
 * runtime and replaces the rate with its own per-step measurement.
 * @param[in] system [const SystemParameters&] Run configuration supplying precision, iterator, grid size, iteration count, backend and device.
 * @return [Metadata] Metadata with every field filled from @p system, the timing store and the compile-time macros.
 */
Metadata collectMetadata( const SystemParameters& system );

/**
 * @brief Reduces the timing store into one row per kernel.
 * Reads a snapshot: the solver thread appends to the timing store while this
 * runs.
 * @param[in] opts [const AggregateOptions&] Filter, warmup, and window applied to the samples.
 * @return [std::vector<KernelStats>] One KernelStats row per surviving kernel; the "Main-Loop" outer timer is skipped.
 */
std::vector<KernelStats> aggregateKernels( const AggregateOptions& opts = {} );

/**
 * @brief Timestamp-based run id, one file per run, e.g. "20260806_120000".
 * @return [std::string] Run id with second resolution, e.g. "20261110_140300".
 */
std::string makeRunId();

/**
 * @brief Write the JSON document (stable key order) to @p path.
 * @param[in] path [const std::string&] Destination file.
 * @param[in] meta [const Metadata&] Run metadata for the header block.
 * @param[in] kernels [const std::vector<KernelStats>&] Aggregated rows.
 * @return [bool] false when the file cannot be opened or written.
 */
bool exportToJson( const std::string& path, const Metadata& meta, const std::vector<KernelStats>& kernels );

/**
 * @brief Write the flat CSV (one row per kernel) to @p path.
 * The cost columns are appended after the original seven so that existing
 * diffs, the harness's append-mode CSV, and external scripts keep their column
 * positions. The percentage column stays empty when no bandwidth was measured,
 * so an unmeasurable value is never written as zero.
 * @param[in] path [const std::string&] Destination file.
 * @param[in] kernels [const std::vector<KernelStats>&] Aggregated rows.
 * @return [bool] false when the file cannot be opened or written.
 */
bool exportToCsv( const std::string& path, const std::vector<KernelStats>& kernels );

/**
 * @brief Writes the per-sample capture-window series (kernel,sample,time_us) to @p path.
 * @param[in] path [const std::string&] Destination file.
 * @param[in] filter [const std::string&] Kernel-name glob; empty selects every kernel.
 * @return [bool] false when the file could not be opened or written.
 */
bool exportSeriesCsv( const std::string& path, const std::string& filter = "" );

/**
 * @brief Collects metadata and aggregates and writes the full benchmark export set into @p dir.
 * @param[in] system [const SystemParameters&] Parameters of the run being exported.
 * @param[in] dir [const std::string&] Destination directory; created when missing.
 * @return [std::string] Run id on success, empty when a file could not be written.
 */
std::string exportRun( const SystemParameters& system, const std::string& dir );

/**
 * @brief Builds the aligned summary table printed by `--benchmark verbose`.
 * The roofline caveat is printed next to the number it qualifies: the ideal
 * assumes one pass over each buffer, so the percentage is a fraction of that
 * bound and not a hardware-utilisation figure.
 * @param[in] meta [const Metadata&] Run metadata shown in the header block.
 * @param[in] kernels [const std::vector<KernelStats>&] Aggregated rows.
 * @return [std::string] Multi-line table.
 */
std::string textSummary( const Metadata& meta, const std::vector<KernelStats>& kernels );

}
