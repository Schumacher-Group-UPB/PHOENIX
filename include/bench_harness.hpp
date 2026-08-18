#pragma once

// Informal benchmark harness (subplan 10): runs a config matrix (one full
// runstring per line of a spec file) back-to-back with steady-state timing
// (warmup + recorded reps, median per-step wall time) and emits a compact
// comparison report (console table + appendable CSV under `baselines/`).
//
// No acceptance thresholds — results are informational (D-16/D-23). The
// per-kernel breakdown reuses the BenchmarkExport aggregation, so the harness
// stays thin: it drives the solver, times each step, and reduces the existing
// TimeIt instrumentation.
//
// The implementation lives in source/bench_harness.cu (nvcc) because it drives
// Solver (solver.hpp is not host-compiler-safe).

#include <string>
#include "system/system_parameters.hpp"

namespace PHOENIX::BenchHarness {

// Runs every config in options.harness.spec, one solver run per line, and
// appends the summary CSV to options.harness.out. Returns a process exit code.
int run( const SystemParameters::HarnessConfig& config );

} // namespace PHOENIX::BenchHarness
