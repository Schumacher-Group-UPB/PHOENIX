#pragma once

/**
 * @file harness.hpp
 * @brief Standard simulation harness: the regular HEADLESS run (solver setup,
 *        worker thread, benchmark auto-export, final summaries).
 *
 * main() only parses the command line and dispatches between this, the
 * interactive GUI (include/gui_mode.hpp) and the benchmark harnesses.
 *
 * The implementation lives in source/harness.cpp; it drives Solver
 * (solver.hpp is host-compiler safe).
 */

namespace PHOENIX {
class SystemParameters;
struct ProjectDirective;

/**
 * @brief Headless simulation run mode.
 */
namespace Harness {

/**
 * @brief Runs the simulation to completion and performs the end-of-run
 *        exports/summaries.
 *
 * @param system   the parsed run configuration.
 * @param project  the parsed `--project import|export` directive (a
 *                 default-constructed ProjectDirective when there is none): an
 *                 IMPORT restores a .phoenix after the solver is initialized;
 *                 an EXPORT (or the default) writes one at end-of-run.
 * @return a process exit code.
 */
int runSimulation( SystemParameters& system, const ProjectDirective& project );

} // namespace Harness
} // namespace PHOENIX
