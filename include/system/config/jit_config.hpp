#pragma once

/**
 * @file jit_config.hpp
 * @brief `--jit` compile-scheduling, caching and kernel-dump policy.
 */

#include <string>

#include "core/types.hpp"
#include "system/config/debug_config.hpp"

namespace PHOENIX {

/**
 * @brief `--jit [nostall | stall | stallfor <ps>] [alwaysrecompile]
 *        [cache <dir> | nocache] [noprewarm] [workers <n>] [verbose]
 *        [debug [kernels [<glob>]] [path <dir>] [stdout] [cuda]]`.
 * @note Only `-bake` recompiles during a run; these fields decide what the solver does
 * while a rebuild is in flight. The first compile of a kernel always blocks.
 */
struct JitConfig {
    /**
     * @brief What to do while a recompile is in flight.
     */
    enum class Stall { No, Always, After };

    Stall       stall = Stall::No;        ///< In-flight recompile policy.
    Type::real  stall_for = 0.0;          ///< ps of SIMULATION time (Stall::After).
    bool        always_recompile = false; ///< Ignore stored PTX on load (still stores).
    bool        no_cache = false;         ///< No disk cache at all (no load, no store).
    std::string cache_dir;                ///< "" = PHOENIX_CACHE_DIR, else ~/.cache/phoenix.
    bool        prewarm = true;           ///< Eager stage-1 compile at solver init.
    int         workers = 0; ///< Compile worker threads; 0 follows `--threads`.
    bool        verbose = false;          ///< Per-compile timings + stall reporting.

    DebugConfig debug; ///< `--jit debug ...` kernel-source dumping — see DebugConfig.
};
}
