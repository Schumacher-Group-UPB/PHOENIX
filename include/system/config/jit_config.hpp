#pragma once

#include <string>

#include "core/types.hpp"
#include "system/config/debug_config.hpp"

namespace PHOENIX {

/**
 * @file jit_config.hpp
 * @brief `--jit` compile-scheduling, caching and kernel-dump policy.
 */

/**
 * @brief `--jit [nostall | stall | stallfor <ps>] [alwaysrecompile]
 *        [cache <dir> | nocache] [noprewarm] [workers <n>] [verbose]
 *        [debug [kernels [<glob>]] [path <dir>] [stdout] [cuda]]`.
 *
 * The `debug` keyword (and its `kernels` synonym) enables the developer
 * kernel-source dump that used to live under the standalone `--debug` flag: it
 * belongs here because it inspects the JIT pipeline, not the run.
 *
 * How the JIT schedules its compiles. Only `-bake` produces recompiles during a
 * run (a baked value edit changes the emitted source, so the kernel it was baked
 * into must be rebuilt); this decides what the solver does while that rebuild is
 * in flight.
 *
 * The default keeps the solver stepping on the PREVIOUS variant of the same
 * kernel until the new one is ready — never a stall, but a window of steps
 * computed with the old constants. `stall` trades that window for a pause;
 * `stallfor` allows a bounded window. The very first compile of a kernel has no
 * previous variant to fall back on and therefore always blocks.
 */
struct JitConfig {
    /**
     * What to do while a recompile is in flight.
     *   - `No`     — keep stepping on the old variant, swap in when ready (default);
     *   - `Always` — never run a superseded variant; block until the new one is ready;
     *   - `After`  — run the old variant for at most `stall_for` ps, then block.
     */
    enum class Stall { No, Always, After };

    Stall       stall = Stall::No;        ///< In-flight recompile policy.
    Type::real  stall_for = 0.0;          ///< ps of SIMULATION time (Stall::After).
    bool        always_recompile = false; ///< Ignore stored PTX on load (still stores).
    bool        no_cache = false;         ///< No disk cache at all (no load, no store).
    std::string cache_dir;                ///< "" = PHOENIX_CACHE_DIR, else ~/.cache/phoenix.
    bool        prewarm = true;           ///< Eager stage-1 compile at solver init.
    /**
     * Compile worker threads. 0 = follow `--threads` (the host thread count,
     * which itself defaults to hardware_concurrency() - 1), so the JIT compiles
     * on the same pool size the user asked the host to use unless overridden.
     */
    int         workers = 0;
    bool        verbose = false;          ///< Per-compile timings + stall reporting.

    /** @brief `--jit debug ...` kernel-source dumping — see DebugConfig. */
    DebugConfig debug;
};

} // namespace PHOENIX
