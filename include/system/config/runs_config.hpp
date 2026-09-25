#pragma once

#include <string>

namespace PHOENIX {

/**
 * @file runs_config.hpp
 * @brief `--runs` production batch configuration (M6.4).
 */

/**
 * @brief Production batch mode: run one complete runstring per line of `spec`
 *        SEQUENTIALLY inside a single process. The point is JIT/disk-cache reuse:
 *        cold-start and compile cost dominate many-small-run workloads, and a
 *        single process pays them once per distinct kernel instead of once per
 *        run. Unlike `--harness` this performs clean production runs (no
 *        injected instrumentation) and writes each run's real outputs.
 */
struct RunsConfig {
    std::string spec;              ///< Spec file: one full runstring per line, '#' comments.
    std::string path;              ///< Root for the per-run subdirectories (empty = the global --path).
    bool        continue_on_error = false; ///< Keep going after a failed runstring (default: stop).
    std::string name = "run";      ///< Prefix for each per-run subdirectory.
};

} // namespace PHOENIX
