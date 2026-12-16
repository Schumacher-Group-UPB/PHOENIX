/**
 * @file execution_fused.cpp
 * @brief The fused tiled execution strategy and its fallback to the sequential path.
 */

#include "solver/execution_strategy.hpp"

#include <atomic>

#include "backend/dispatcher.hpp"
#include "backend/dispatcher_steps.hpp"
#include "backend/step_dispatch.hpp"
#include "misc/print.hpp"

namespace PHOENIX {

namespace {

std::atomic<bool> g_adaptive_noted{ false }; ///< Guards the one-time adaptive-fallback note. The shared-memory fit verdict and its note live on the Dispatcher, which owns the cache; this flag is only reached for an adaptive plan, which SolverFactory::create already rejects for a normal run, so a process-global is enough.

}

FusedTiledStrategy::FusedTiledStrategy( Dispatcher& dispatcher ) : dispatcher_( dispatcher ) {}

void FusedTiledStrategy::executeStep( const StepPlan& plan, bool variable_time_step ) {
    if ( plan.adaptive || variable_time_step ) {
        if ( !g_adaptive_noted.exchange( true ) )
            PHOENIX::print::warn( "Fused execution is fixed-step only; using the sequential path for this scheme." );
        dispatchPlan( dispatcher_, plan );
        return;
    }

    if ( !dispatcher_.launchFusedRK( plan ) )
        dispatchPlan( dispatcher_, plan );
}

}

