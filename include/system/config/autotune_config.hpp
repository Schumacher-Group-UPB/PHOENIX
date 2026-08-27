#pragma once

#include <string>
#include <vector>

#include "core/types.hpp"

namespace PHOENIX {

// --autotune [off | on] [blocks <b> <b> ...] [warmup <n>] [reps <n>]
//
// Launch-shape autotuning (D-41): OPT-IN — the default is OFF. Passing
// --autotune (bare or with keywords) enables it: the first run for a given
// {device, driver, precision, grid, feature flags} sweeps candidate block
// sizes and subgrid layouts, times the dominant kernel families (full
// per-step proxy, warm-up + steady-state median), and caches the winner in
// the JIT disk cache (subplan 19). Later runs load the cached config and
// skip the sweep — tuning must not slow startup beyond the cache check.
//
// Manual overrides always win: an explicit --blocksize or --sg/--subgrids
// freezes that axis (the tuner never overrides a user-chosen value). The
// tuner is skipped entirely when both axes are explicit, when --autotune
// off is given, or when the JIT disk cache is disabled (--jit nocache).
struct AutotuneConfig {
    bool enabled = false;
    // --autotune force: re-run the sweep even when a cached result matches,
    // and overwrite the cache entry with the fresh answer. For re-tuning
    // after a driver/hardware change, or when the machine was busy during
    // the run that produced the cached value. Deliberately separate from
    // `--jit nocache`: that disables the KERNEL cache, so using it to force
    // a re-tune would pay a full recompile for an unrelated reason.
    bool force = false;
    // Directory for the human-readable tuning report (autotune.txt). Empty =
    // the run's --path, so the report lands next to the data it describes;
    // a given value is used as-is. Same shape as DebugConfig::path and
    // HarnessConfig::path. The report is a record for the reader — the
    // machine-readable result still lives in the JIT disk cache.
    std::string path;
    std::vector<Type::uint32> block_sizes = { 128, 256, 512, 1024 };
    int warmup = 10; // launches discarded before timing (steady-state ramp)
    int reps = 30;   // timed launches per candidate; median of these wins
};

} // namespace PHOENIX
