#pragma once

/**
 * @file harness_config.hpp
 * @brief `--harness` config-matrix benchmark configuration.
 */

#include <string>

namespace PHOENIX {

/**
 * @brief Informal benchmark harness: runs a matrix of full runstrings back-to-back, times
 * each steady-state, and writes a comparison report.
 * @note No acceptance gates; unlike `--runs` it injects instrumentation.
 */
struct HarnessConfig {
    std::string spec;         ///< Spec file: one full runstring per line, '#' comments.
    int         warmup = 10;  ///< Steps discarded before timing (steady-state ramp).
    int         reps   = 100; ///< Recorded steps per config (median over these).

    std::string path; ///< Results dir; empty means `<--path>/benchmarks/`, a given value is used absolute.

    bool        detail = false; ///< Also write per-config benchmark_*.json/.csv/_series.csv.
};
}
