#pragma once

/**
 * @file bench_harness.hpp
 * @brief Informal benchmark harness: runs a config matrix back-to-back with
 * steady-state timing and emits a compact comparison report.
 *
 * Each line of the spec file is one full runstring. Timing uses warmup plus recorded
 * reps and a median per-step wall time; the report is a console table plus an
 * appendable CSV under `baselines/`.
 */

#include <string>
#include "system/system_parameters.hpp"

/**
 * @brief Informal benchmark harness run mode.
 */
namespace PHOENIX::BenchHarness {

/**
 * @brief Runs every config in system.harness.spec, one solver run per line, and
 * appends the summary CSV to the resolved results dir.
 * The results directory is the configured `out` path, or the data folder's benchmarks/ subfolder,
 * and the per-config scratch tree lives under it. A config's SystemParameters and FileHandler are
 * destroyed inside runOneConfig, so the scratch directory is removable once that returns.
 * @param[in] system [const SystemParameters&] the parsed run configuration.
 * @return [int] 0 on success; 1 when the spec or the output directory cannot be used, or no config
 * completed.
 * @note The results dir is system.harness.path, or
 * `<system.filehandler.outputPath>/benchmarks/` when empty.
 */
int run( const SystemParameters& system );

}
