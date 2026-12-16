#pragma once

/**
 * @file bench_runs.hpp
 * @brief `--runs` production batch mode: many full runstrings executed sequentially
 * inside one process.
 */

#include "system/system_parameters.hpp"

namespace PHOENIX::BenchRuns {

/**
 * @brief Execute every runstring in `system.runs.spec`, one clean run per line, each in
 * its own `<root>/<name>_NNN/` output directory.
 * Each line is tokenized like every other runstring source, expanded for `--config` exactly as
 * process argv is in main(), and given a `--path` of its own `<root>/<name>_NNN/` directory. A
 * skipped index is written to the manifest and still consumes its directory name, so a resumed
 * batch keeps every run where it was. A run's identity is recorded before it starts, and the
 * record is closed with its status afterwards, so even a crash leaves a reproducible entry. The
 * GUI path passes auto_suffix=false because the per-line directory is already unique, and the
 * headless path clears the process-global suffix so a preceding GUI line cannot redirect it.
 * @param[in] system [const SystemParameters&] the parsed run configuration (spec/path/continue_on_error/name).
 * @return [int] a process exit code: 0 when every run succeeded (or the
 * `--continue-on-error` policy skipped some with at least one success), 1 otherwise.
 */
int run( const SystemParameters& system );

}
