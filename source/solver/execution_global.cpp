// The sequential, global-intermediate ExecutionStrategy: the pre-D1 execution
// path, extracted unchanged behind the seam. Host-compiled and backend-neutral —
// it only drives the Dispatcher's step verbs (through the runtime-index bridge
// of include/backend/step_dispatch.hpp), so a Vulkan-only build reuses it as-is.

#include "solver/execution_strategy.hpp"

#include <stdexcept>

#include "backend/dispatcher.hpp"
#include "backend/dispatcher_steps.hpp"
#include "backend/step_dispatch.hpp"

namespace PHOENIX {

void GlobalIntermediateStrategy::executeStep( const StepPlan& plan, bool /*variable_time_step*/ ) {
    // The dispatcher has already set current_subgrid_; dispatchPlan walks the
    // generated actions and invokes calculateK<Index>/... for this subgrid. The
    // plan is dispatched once per subgrid while solverSequence RECORDS; on replay
    // the recorded graph/command buffer runs and this is never reached.
    dispatchPlan( dispatcher_, plan );
}

std::unique_ptr<ExecutionStrategy> makeExecutionStrategy( ExecutionMode mode, Dispatcher& dispatcher ) {
    switch ( mode ) {
        case ExecutionMode::Sequential:
        case ExecutionMode::Auto:
            // `auto` (D-D1-9) starts on the sequential path; the launch-shape
            // autotuner may re-install a fused strategy from Solver::initialize
            // once it has measured both (no `--autotune` keeps sequential).
            return std::make_unique<GlobalIntermediateStrategy>( dispatcher );
        case ExecutionMode::Fused:
            // The fused strategy falls back to the sequential path itself when
            // the scheme is adaptive or no tile fits (subplan 08), so selecting
            // it is always safe.
            return std::make_unique<FusedTiledStrategy>( dispatcher );
    }
    throw std::invalid_argument( "makeExecutionStrategy: unknown execution mode." );
}

} // namespace PHOENIX
