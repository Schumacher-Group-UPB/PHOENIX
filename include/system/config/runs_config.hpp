#pragma once

#include <string>
#include <vector>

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
    /**
     * @brief `gui` keyword: render executed runs in the interactive GUI.
     *
     * A batch entry launched this way calls GuiMode instead of the headless
     * harness. It blocks until the operator closes the window, then the batch
     * continues with the next entry. `gui_runs` narrows the selection.
     */
    bool gui = false;
    /// @brief Spec-line indices to render when `gui` is set (empty = every executed line).
    std::vector<int> gui_runs;
    /**
     * @brief Spec-line indices to reserve but not execute (`skip <n...>`).
     *
     * The line still consumes its `<name>_NNN` directory, so a resumed batch
     * keeps every run at the original index; the batch manifest records the
     * entry with status "skipped". pyphoenix uses this for `skip_existing=True`.
     */
    std::vector<int> skip;
};

} // namespace PHOENIX
