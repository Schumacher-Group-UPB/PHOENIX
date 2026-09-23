#pragma once

#include <string>

namespace PHOENIX {

/**
 * @file harness_config.hpp
 * @brief `--harness` config-matrix benchmark configuration.
 */

/**
 * @brief Informal benchmark harness: runs a matrix of full runstrings (one per
 *        line in `spec`) back-to-back, times each steady-state, and emits a
 *        comparison report into `path` (default `<--path>/benchmarks/`). No
 *        acceptance gates.
 */
struct HarnessConfig {
    std::string spec;         ///< Spec file: one full runstring per line, '#' comments.
    int         warmup = 10;  ///< Steps discarded before timing (steady-state ramp).
    int         reps   = 100; ///< Recorded steps per config (median over these).

    /**
     * Results dir: empty = `<--path>/benchmarks/`; a given value is used as an
     * absolute path (not resolved relative to the data folder). Named `path` to
     * match `--jit debug path` and `--autotune path`.
     */
    std::string path;

    bool        detail = false; ///< Also write per-config benchmark_*.json/.csv/_series.csv.
};

} // namespace PHOENIX
