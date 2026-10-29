#pragma once

/**
 * @file bench_harness.hpp
 * @brief Informal benchmark harness: runs a config matrix (one full runstring
 *        per line of a spec file) back-to-back with steady-state timing
 *        (warmup + recorded reps, median per-step wall time) and emits a compact
 *        comparison report (console table + appendable CSV under `baselines/`).
 *
 * The appendable summary is `benchmark_harness_v2.csv`: schema v2 added
 * `spec_index` (the config's position in the spec file) and `config` (the
 * per-run runstring as written). The version lives in the file name, so an
 * older v1 file is never appended to with a different column set. An empty
 * per-kernel breakdown is written as an EMPTY cell (and printed as `n/a`), never
 * as a fake 0.000.
 *
 * No acceptance thresholds — results are informational. The per-kernel
 * breakdown reuses the BenchmarkExport aggregation, so the harness stays thin:
 * it drives the solver, times each step, and reduces the existing TimeIt
 * instrumentation.
 *
 * The implementation lives in source/bench_harness.cpp; it drives Solver
 * (solver.hpp is host-compiler safe).
 */

#include <string>
#include "system/system_parameters.hpp"

/**
 * @brief Informal benchmark harness run mode.
 */
namespace PHOENIX::BenchHarness {

/**
 * @brief Runs every config in system.harness.spec, one solver run per line, and
 *        appends the summary CSV to the resolved results dir.
 *
 * The results dir is system.harness.path, or
 * `<system.filehandler.outputPath>/benchmarks/` when empty.
 *
 * @param system  the parsed run configuration.
 * @return a process exit code.
 */
int run( const SystemParameters& system );

} // namespace PHOENIX::BenchHarness
