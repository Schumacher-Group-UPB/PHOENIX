#pragma once

#include <string>

namespace PHOENIX {

// Informal benchmark harness: runs a matrix of full runstrings (one per line
// in `spec`) back-to-back, times each steady-state, and emits a comparison
// report into `path` (default <--path>/benchmarks/). No acceptance gates.
struct HarnessConfig {
    std::string spec;   // spec file: one full runstring per line, '#' comments
    int         warmup = 10;  // steps discarded before timing (steady-state ramp)
    int         reps   = 100; // recorded steps per config (median over these)
    // Results dir: empty = <--path>/benchmarks/; a given value is used as an
    // absolute path (not resolved relative to the data folder). Named `path`
    // to match --debug path and --autotune path; the keyword used to be `out`.
    std::string path;
    bool        detail = false;     // also write per-config benchmark_*.json/.csv/_series.csv
};

} // namespace PHOENIX
