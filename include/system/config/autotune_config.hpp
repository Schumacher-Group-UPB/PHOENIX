#pragma once

#include <string>
#include <vector>

#include "core/types.hpp"

namespace PHOENIX {

/**
 * @file autotune_config.hpp
 * @brief Configuration for `--autotune` launch-shape tuning.
 */

/**
 * @brief `--autotune [off | on | force] [blocks <b> <b> ...] [warmup <n>] [reps <n>]`.
 *
 * Launch-shape autotuning is OPT-IN: the default is OFF. When enabled, the first
 * run for a given {device, driver, precision, grid, feature flags} sweeps
 * candidate block sizes and subgrid layouts, times the dominant kernel families
 * (full per-step proxy, warm-up + steady-state median), and caches the winner in
 * the JIT disk cache. Later runs load the cached config and skip the sweep, so
 * tuning never slows startup beyond the cache check.
 *
 * Manual overrides always win: an explicit `--solver ... blocksize` or
 * `--solver ... subgrid` freezes that axis (the tuner never overrides a
 * user-chosen value). The tuner is skipped entirely when both axes are explicit,
 * when `--autotune off` is given, or when the JIT disk cache is disabled
 * (`--jit nocache`).
 */
struct AutotuneConfig {
    bool enabled = false; ///< True when tuning is requested.

    /**
     * `--autotune force`: re-run the sweep even when a cached result matches, and
     * overwrite the cache entry with the fresh answer. For re-tuning after a
     * driver/hardware change, or when the machine was busy during the run that
     * produced the cached value. Deliberately separate from `--jit nocache`:
     * that disables the KERNEL cache, so using it to force a re-tune would pay a
     * full recompile for an unrelated reason.
     */
    bool force = false;

    /**
     * Directory for the human-readable autotune.txt report. Empty = the run's
     * `--path`, so the report lands next to the data it describes; a given value
     * is used as-is. Same shape as DebugConfig::path and HarnessConfig::path. The
     * report is a record for the reader; the machine-readable result still lives
     * in the JIT disk cache.
     */
    std::string path;

    std::vector<Type::uint32> block_sizes = { 128, 256, 512, 1024 }; ///< Candidate block sizes to sweep.
    int warmup = 10; ///< Launches discarded before timing (steady-state ramp).
    int reps = 30;   ///< Timed launches per candidate; the median wins.
};

} // namespace PHOENIX
