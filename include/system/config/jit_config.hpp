#pragma once

#include <string>

#include "core/types.hpp"

namespace PHOENIX {

// --jit [nostall | stall | stallfor <ps>] [alwaysrecompile] [cache <dir> |
//       nocache] [noprewarm] [workers <n>] [verbose]
//
// How the JIT schedules its compiles. Only `-bake` produces recompiles during
// a run (a baked value edit changes the emitted source, so the kernel it was
// baked into must be rebuilt); this decides what the solver does while that
// rebuild is in flight.
//
// The default keeps the solver stepping on the PREVIOUS variant of the same
// kernel until the new one is ready — never a stall, but a window of steps
// computed with the old constants. `stall` trades that window for a pause;
// `stallfor` allows a bounded window. Note the very first compile of a kernel
// has no previous variant to fall back on and therefore always blocks.
struct JitConfig {
    // No  = keep stepping on the old variant, swap in when ready (default)
    // Always = never run a superseded variant; block until the new one is ready
    // After  = run the old variant for at most `stall_for` ps, then block
    enum class Stall { No, Always, After };

    Stall       stall = Stall::No;
    Type::real  stall_for = 0.0;      // ps of SIMULATION time (Stall::After)
    bool        always_recompile = false; // ignore stored PTX on load (still stores)
    bool        no_cache = false;     // no disk cache at all (no load, no store)
    std::string cache_dir;            // "" = PHOENIX_CACHE_DIR, else ~/.cache/phoenix
    bool        prewarm = true;       // eager stage-1 compile at solver init
    int         workers = 1;          // compile worker threads
    bool        verbose = false;      // per-compile timings + stall reporting
};

} // namespace PHOENIX
