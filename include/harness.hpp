#pragma once

/**
 * @file harness.hpp
 * @brief Standard simulation harness: the regular HEADLESS run (solver setup, worker
 * thread, benchmark auto-export, final summaries).
 */

namespace PHOENIX {
class SystemParameters;
struct ProjectDirective;

/**
 * @brief Headless simulation run mode.
 */
namespace Harness {

/**
 * @brief Runs the simulation to completion and performs the end-of-run exports and
 * summaries.
 * The backend-migration self-test runs before any output so a successful round trip has to
 * leave the state bit-identical; its presence must not change the result. No project file is
 * written unless the directive asks for it or the timeline requests an export. Teardown joins
 * the worker instead of calling stop(): the worker's own loop condition is the termination
 * criterion, and stop() would both abort the run at its next output step and destroy the solver
 * that finish() still needs.
 * @param[in,out] system [SystemParameters&] the parsed run configuration.
 * @param[in] project [const ProjectDirective&] the parsed `--project import|export` directive: an IMPORT restores a
 * .phoenix after the solver is initialized, an EXPORT (or the default) writes one at
 * end-of-run.
 * @return [int] a process exit code.
 */
int runSimulation( SystemParameters& system, const ProjectDirective& project );

}
}
