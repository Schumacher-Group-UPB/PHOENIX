/**
 * @file execution_global.cpp
 * @brief The sequential execution strategy and the strategy factory.
 */

#include "solver/execution_strategy.hpp"

#include <stdexcept>

#include "backend/dispatcher.hpp"
#include "backend/dispatcher_steps.hpp"
#include "backend/step_dispatch.hpp"

namespace PHOENIX {

void GlobalIntermediateStrategy::executeStep( const StepPlan& plan, bool ) {
    dispatchPlan( dispatcher_, plan );
}

std::unique_ptr<ExecutionStrategy> makeExecutionStrategy( ExecutionMode mode, Dispatcher& dispatcher ) {
    switch ( mode ) {
        case ExecutionMode::Sequential:
        case ExecutionMode::Auto:
            return std::make_unique<GlobalIntermediateStrategy>( dispatcher );
        case ExecutionMode::Fused:
            return std::make_unique<FusedTiledStrategy>( dispatcher );
    }
    throw std::invalid_argument( "makeExecutionStrategy: unknown execution mode." );
}

}

