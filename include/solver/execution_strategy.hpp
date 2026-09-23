#pragma once

/**
 * @file execution_strategy.hpp
 * @brief The pluggable "what runs per subgrid for a generated StepPlan" seam.
 *
 * A generated `StepPlan` (include/solver/iterator/step_plan.hpp) is executed by
 * an `ExecutionStrategy`. The Dispatcher's `solverSequence` still owns the plan
 * recording/replay and the once-per-step halo sync, and invokes the strategy
 * once PER SUBGRID while it RECORDS; on replay the recorded graph/command buffer
 * runs and the strategy is never called, so the virtual dispatch adds no
 * per-iteration cost (D-D1-2/D-D1-6).
 *
 * Two implementations are planned: the sequential, global-intermediate path
 * (today's behaviour, `GlobalIntermediateStrategy`) and a local/fused tiled path
 * that keeps the RK stages in registers/shared memory (`FusedTiledStrategy`,
 * subplan 08).
 *
 * HOST-ONLY and backend-neutral: only a `Dispatcher&` is stored, so a CUDA-free
 * build compiles this header.
 */

#include <memory>

#include "solver/iterator/step_plan.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {

class Dispatcher;

/**
 * @brief One execution of a generated plan over one subgrid.
 *
 * Called by the Dispatcher's `solverSequence` content lambda once per subgrid
 * while the plan RECORDS — never on replay. Implementations launch whatever the
 * plan's actions require for the dispatcher's current subgrid.
 */
class ExecutionStrategy {
   public:
    virtual ~ExecutionStrategy() = default;

    /**
     * @brief Execute @p plan for the dispatcher's current subgrid.
     *
     * @param plan                the generated stage sequence (fixed or adaptive).
     * @param variable_time_step  true on the adaptive path. The sequential
     *                            strategy ignores it (the plan passed in already
     *                            encodes which sequence to run); a fused strategy
     *                            uses it to fall back when it cannot handle
     *                            adaptive schemes.
     */
    virtual void executeStep( const StepPlan& plan, bool variable_time_step ) = 0;
};

/**
 * @brief The sequential, global-intermediate strategy: today's execution path.
 *
 * Dispatches the plan's actions to the Dispatcher's templated step verbs, which
 * read/write the global-memory K-stage matrices exactly as the pre-D1
 * hand-unrolled schemes did. A verbatim extraction, not a reimplementation.
 */
class GlobalIntermediateStrategy final : public ExecutionStrategy {
   public:
    /** @param dispatcher  the backend dispatcher owning the step verbs. */
    explicit GlobalIntermediateStrategy( Dispatcher& dispatcher ) : dispatcher_( dispatcher ) {}

    void executeStep( const StepPlan& plan, bool variable_time_step ) override;

   private:
    Dispatcher& dispatcher_; ///< the dispatcher the plan is dispatched against
};

/**
 * @brief The local/fused tiled strategy: one tiled kernel per subgrid.
 *
 * For a fixed-step plan it asks the dispatcher to run the whole stage sequence as
 * one fused kernel (D1 subplan 08); it falls back to the identical
 * `GlobalIntermediateStrategy` path — with a one-time note — when the plan is
 * adaptive or when no fused variant fits the shared-memory budget. The
 * capability/space decision is settled on the first executed plan and cached, so
 * a run never mixes the two paths step to step.
 */
class FusedTiledStrategy final : public ExecutionStrategy {
   public:
    /** @param dispatcher  the backend dispatcher owning the fused launch verb. */
    explicit FusedTiledStrategy( Dispatcher& dispatcher );

    void executeStep( const StepPlan& plan, bool variable_time_step ) override;

   private:
    Dispatcher& dispatcher_; ///< the dispatcher the plan is dispatched against
};

/**
 * @brief Build the execution strategy selected by the run's execution mode.
 *
 * `Sequential` returns a `GlobalIntermediateStrategy`; `Fused` returns a
 * `FusedTiledStrategy`, which runs a fixed-step plan as one tiled kernel per
 * subgrid and transparently falls back to the sequential plan when the scheme is
 * adaptive or no tile fits shared memory.
 *
 * @param mode        the run's execution mode.
 * @param dispatcher  the dispatcher the strategy executes against.
 * @return            the constructed strategy.
 */
std::unique_ptr<ExecutionStrategy> makeExecutionStrategy( ExecutionMode mode, Dispatcher& dispatcher );

} // namespace PHOENIX
