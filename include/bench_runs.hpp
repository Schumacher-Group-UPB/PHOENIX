#pragma once

/**
 * @file bench_runs.hpp
 * @brief `--runs` production batch mode (M6.4): many full runstrings executed
 *        sequentially inside one process.
 *
 * The implementation lives in source/bench_runs.cpp; it drives
 * Harness::runSimulation (solver.hpp is host-compiler safe).
 */

#include "system/system_parameters.hpp"

namespace PHOENIX::BenchRuns {

/**
 * @brief Execute every runstring in `system.runs.spec`, one clean run per line,
 *        each in its own `<root>/<name>_NNN/` output directory.
 *
 * @param system  the parsed run configuration (spec/path/continue_on_error/name).
 * @return a process exit code: 0 when every run succeeded (or was skipped by
 *         `--continue-on-error` policy with at least one success), 1 otherwise.
 */
int run( const SystemParameters& system );

} // namespace PHOENIX::BenchRuns
