// The local/fused tiled ExecutionStrategy (D1 subplan 08): runs a fixed-step plan
// as ONE fused kernel per subgrid through the dispatcher's launchFusedRK() verb,
// and falls back to the identical sequential path when the scheme is adaptive or
// no fused tile fits shared memory.
//
// HOST-COMPILED and backend-neutral: the only device work is the dispatcher's
// fused launch verb (declared in backend/dispatcher.hpp, defined in
// backend/dispatcher_steps.hpp), so a Vulkan-only build reuses this file as-is.

#include "solver/execution_strategy.hpp"

#include <atomic>

#include "backend/dispatcher.hpp"
#include "backend/dispatcher_steps.hpp"
#include "backend/step_dispatch.hpp"
#include "misc/print.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Guards the one-time adaptive-fallback note.
 *
 * The space fallback's note lives on the Dispatcher (it owns the fit verdict and
 * caches it); this one is only reached for an adaptive plan, which a normal run
 * already rejects in SolverFactory::create, so a process-global is enough.
 */
std::atomic<bool> g_adaptive_noted{ false };

} // namespace

FusedTiledStrategy::FusedTiledStrategy( Dispatcher& dispatcher ) : dispatcher_( dispatcher ) {}

void FusedTiledStrategy::executeStep( const StepPlan& plan, bool variable_time_step ) {
    // Capability gate: an adaptive/embedded-pair plan is not represented as a
    // fused kernel (the emitter rejects it). The run stays on the sequential
    // path for every subgrid.
    if ( plan.adaptive || variable_time_step ) {
        if ( !g_adaptive_noted.exchange( true ) )
            PHOENIX::print::warn( "Fused execution is fixed-step only; using the sequential path for this scheme." );
        dispatchPlan( dispatcher_, plan );
        return;
    }

    // Fixed-step: the whole stage sequence runs as one tiled kernel per subgrid.
    // `launchFusedRK` returns false — without launching — when no tile fits, and
    // caches that verdict on the dispatcher, so the probe and its note run at
    // most once per run.
    if ( !dispatcher_.launchFusedRK( plan ) )
        dispatchPlan( dispatcher_, plan );
}

} // namespace PHOENIX
