#pragma once

#include <cstddef>
#include <string>

#include "core/types.hpp"

namespace PHOENIX {

/**
 * @file benchmark_config.hpp
 * @brief Runtime `--benchmark` configuration.
 */

/**
 * @brief RUNTIME benchmark configuration. CLI-parsed at startup and
 *        live-editable from the benchmark window; both drive the same per-step
 *        active check.
 *
 * "Runtime" is the operative word: this samples kernels IN SITU, by timestamping
 * a live simulation's execution plan. That is what makes it useful as a live
 * readout, and also what makes it an approximation — the instrumentation is not
 * free, and it is not equally not-free across backends (CUDA carries per-kernel
 * event nodes inside the captured graph; Vulkan writes timestamps into an
 * already-serial command buffer). The `--harness` two-pass report measures that
 * overhead and prints it.
 *
 * For authoritative per-kernel numbers use the ISOLATED kernel benchmark,
 * `--benchmark kernels` (KernelsConfig below), which is a separate run mode and
 * carries no observer effect at all.
 */
struct BenchmarkConfig {
    bool        enabled = false; ///< True when runtime sampling is requested.
    Type::real  from    = 0.0;   ///< ps; start of the record window.
    Type::real  to      = 0.0;   ///< ps; end of the record window, 0 == t_end.
    std::string filter;          ///< Export-only kernel-name glob ("" = all kernels).
    std::string path;            ///< Output dir override ("" = filehandler.outputPath).
    int         warmup  = 0;     ///< Discard the first N samples per kernel from stats.
    int         iter    = 0;     ///< Stop recording after N steps (0 = unlimited).
    int         verbose = 0;     ///< Print a text summary at simulation end.
    size_t      max_space = 0;   ///< Bytes cap for the in-memory benchmark cache (0 = 1 GB).

    /**
     * Device bandwidth in GB/s for the roofline. 0 = measure it with the STREAM
     * probe at startup, which is the honest default; set it to compare against a
     * vendor datasheet figure instead.
     */
    double      peak_gbs = 0.0;

    /**
     * Read the plan's timestamps back every nth step. Each readback costs a
     * device sync; every other step is an untouched plan replay. A long run still
     * yields plenty of samples, so this trades sample count for the overhead that
     * would otherwise make benchmarking unusable.
     */
    int         every   = 10;

    /**
     * `--benchmark kernels ...`: the ISOLATED kernel benchmark.
     *
     * A run mode, not a sampling option. It builds the full system from an
     * ordinary runstring (pump, pulse, initial state — everything), then instead
     * of simulating, runs each kernel on its own and reports how long it takes.
     * No physics is produced and the results are discarded.
     *
     * It carries no observer effect because it times BATCHES rather than
     * individual launches (backend/kernel_timing.hpp): no events, no timestamp
     * queries, no per-launch synchronization on either backend.
     */
    struct KernelsConfig {
        bool enabled = false; ///< True when the isolated benchmark run mode is selected.
        int  warmup  = 5;     ///< Untimed batch replays before measuring.
        int  batch   = 32;    ///< Launches recorded into one plan.
        int  reps    = 20;    ///< Timed replays of that plan.

        /**
         * Highest summation order to sweep. 0 = the iterator's k_max. A larger
         * value sweeps beyond what this run's iterator uses, which is the point:
         * the cost curve tells you what a higher-order iterator would cost before
         * you switch to one.
         */
        int  maxorder = 0;

        /**
         * Also measure each kernel cache-COLD, by evicting L2 between launches.
         * On by default: the hot number alone reads as faster than any real step
         * can be, because a real step's neighbouring kernels evict what this one
         * just loaded.
         */
        bool cold = true;

        /**
         * Size in MiB of the buffer swept to evict L2. 0 = derive it from the
         * device (2x the reported L2 on CUDA; a default on Vulkan, which has no
         * standard query for it).
         */
        int  flushmb = 0;
    } kernels;

    /** @brief Effective cache cap: explicit value or the default 1 GB. */
    size_t maxSpaceBytes() const {
        return max_space > 0 ? max_space : ( size_t )1024 * 1024 * 1024;
    }
};

} // namespace PHOENIX
