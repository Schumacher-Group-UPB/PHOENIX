#pragma once

/**
 * @file autotune_config.hpp
 * @brief Configuration for `--autotune` launch-shape tuning.
 */

#include <string>
#include <vector>

#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief `--autotune [off | on | force] [blocks <b> <b> ...] [warmup <n>] [reps <n>]`.
 * The winning shape is cached in the JIT disk cache, so only the first run for a given
 * device, driver, precision and grid pays for the sweep.
 * @note Opt-in and off by default. An explicit `--solver ... blocksize` or `subgrid`
 * freezes that axis, so the tuner never overrides a user-chosen value.
 */
struct AutotuneConfig {
    bool enabled = false; ///< True when tuning is requested.

    bool force = false; ///< `--autotune force`: re-sweep and overwrite the cached result.

    std::string path; ///< Directory for the human-readable autotune report; empty means the run's `--path`. @note Independent of `--jit nocache`, which disables the kernel cache, not the report.

    std::vector<Type::uint32> block_sizes = { 128, 256, 512, 1024 }; ///< Candidate block sizes to sweep.
    int warmup = 10; ///< Launches discarded before timing (steady-state ramp).
    int reps = 30;   ///< Timed launches per candidate; the median wins.
};
}
