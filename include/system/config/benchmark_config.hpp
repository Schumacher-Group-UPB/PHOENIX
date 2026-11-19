#pragma once

/**
 * @file benchmark_config.hpp
 * @brief Runtime `--benchmark` configuration.
 */

#include <cstddef>
#include <string>

#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief RUNTIME benchmark configuration: CLI-parsed at startup and live-editable from the
 * benchmark window.
 * @note Samples kernels in situ by timestamping a live execution plan, so the numbers carry
 * the observer effect. Use `--benchmark kernels` for isolated per-kernel figures.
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

    double      peak_gbs = 0.0; ///< Device bandwidth in GB/s for the roofline; 0 measures it with the STREAM probe.

    int         every   = 10; ///< Read the plan's timestamps back every nth step.

    /**
     * @brief `--benchmark kernels ...`: the ISOLATED kernel benchmark, a run mode rather
     * than a sampling option.
     * @note Builds the system from an ordinary runstring, then times each kernel on its own
     * and discards the results. No observer effect: it times batches, not launches.
     */
    struct KernelsConfig {
        bool enabled = false; ///< True when the isolated benchmark run mode is selected.
        int  warmup  = 5;     ///< Untimed batch replays before measuring.
        int  batch   = 32;    ///< Launches recorded into one plan.
        int  reps    = 20;    ///< Timed replays of that plan.

        int  maxorder = 0; ///< Highest summation order to sweep; 0 = the iterator's k_max.

        bool cold = true; ///< Also measure each kernel cache-cold by evicting L2 between launches.

        int  flushmb = 0; ///< Size in MiB of the buffer swept to evict L2; 0 derives it from the device.
    } kernels;

    /**
     * @brief Effective cache cap: explicit value or the default 1 GB.
     * @return [size_t] Cap in bytes.
     */
    size_t maxSpaceBytes() const {
        return max_space > 0 ? max_space : ( size_t )1024 * 1024 * 1024;
    }
};
}
