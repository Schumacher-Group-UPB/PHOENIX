#pragma once

/**
 * @file runs_config.hpp
 * @brief `--runs` production batch configuration.
 */

#include <string>
#include <vector>

namespace PHOENIX {

/**
 * @brief Production batch mode: one complete runstring per line of `spec`, run
 *        sequentially inside one process.
 * The single process is the point: JIT and disk-cache reuse pay cold-start and compile
 * cost once per distinct kernel instead of once per run. Unlike `--harness` these are
 * clean production runs that write each run's real outputs.
 */
struct RunsConfig {
    std::string spec;              ///< Spec file: one full runstring per line, '#' comments.
    std::string path;              ///< Root for the per-run subdirectories (empty = the global --path).
    bool        continue_on_error = false; ///< Keep going after a failed runstring (default: stop).
    std::string name = "run";      ///< Prefix for each per-run subdirectory.
    bool gui = false; ///< `gui` keyword: render executed runs in the interactive GUI.
    std::vector<int> gui_runs; ///< Spec-line indices to render when `gui` is set (empty = every executed line).
    std::vector<int> skip; ///< Spec-line indices to reserve but not execute (`skip <n...>`). @note A skipped line still consumes its `<name>_NNN` directory, so a resumed batch keeps every run at its original index.
};
}
