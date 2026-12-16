#pragma once

/**
 * @file execution_strategy.hpp
 * @brief The pluggable "what runs per subgrid for a generated StepPlan" seam.
 *
 * Host-only and backend-neutral: only a `Dispatcher&` is stored, so a CUDA-free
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
 * Called by the Dispatcher's `solverSequence` content lambda once per subgrid while the plan
 * records, never on replay, so the virtual dispatch costs nothing per iteration.
 */
class ExecutionStrategy {
   public:
    /**
     * @brief Destroys the strategy.
     */
    virtual ~ExecutionStrategy() = default;

    /**
     * @brief Execute @p plan for the dispatcher's current subgrid.
     * @param[in] plan [const StepPlan&] The generated stage sequence (fixed or adaptive).
     * @param[in] variable_time_step [bool] true on the adaptive path; the sequential strategy ignores it,
     * since the plan already encodes which sequence to run.
     */
    virtual void executeStep( const StepPlan& plan, bool variable_time_step ) = 0;
};

/**
 * @brief The sequential, global-intermediate strategy: the default execution path.
 *
 * Dispatches the plan's actions to the Dispatcher's templated step verbs, which read and write
 * the global-memory K-stage matrices.
 */
class GlobalIntermediateStrategy final : public ExecutionStrategy {
   public:
    /**
     * @brief Binds the strategy to the dispatcher whose step verbs it calls.
     * @param[in,out] dispatcher [Dispatcher&] The backend dispatcher owning the step verbs.
     */
    explicit GlobalIntermediateStrategy( Dispatcher& dispatcher ) : dispatcher_( dispatcher ) {}

    /**
     * @brief Dispatches the plan's actions against the dispatcher's current subgrid.
     * The dispatcher has already set current_subgrid_. The plan is dispatched once per subgrid while
     * the sequence records; on replay the recorded graph or command buffer runs and this is never
     * reached, so the virtual dispatch costs nothing per iteration.
     * @param[in] plan [const StepPlan&] Stage sequence to dispatch for the current subgrid.
     * @param[in] variable_time_step [bool] `true` for the adaptive path with the embedded error estimate.
     */
    void executeStep( const StepPlan& plan, bool variable_time_step ) override;

   private:
    Dispatcher& dispatcher_; ///< the dispatcher the plan is dispatched against
};

/**
 * @brief The local/fused tiled strategy: one tiled kernel per subgrid.
 *
 * Falls back to the identical GlobalIntermediateStrategy path, with a one-time note, when the
 * plan is adaptive or no fused variant fits the shared-memory budget.
 * @note The capability and shared-memory decision is settled on the first executed plan and
 * cached, so a run never mixes the two paths step to step.
 */
class FusedTiledStrategy final : public ExecutionStrategy {
   public:
    /**
     * @brief Binds the strategy to the dispatcher whose fused launch verb it drives.
     * @param[in,out] dispatcher [Dispatcher&] The backend dispatcher owning the fused launch verb.
     */
    explicit FusedTiledStrategy( Dispatcher& dispatcher );

    /**
     * @brief Runs the plan as one fused kernel per subgrid, or falls back to the sequential path.
     * A fused kernel cannot represent an adaptive/embedded pair because the emitter rejects it, so
     * such a plan takes the sequential path and says so once. For a fixed-step plan launchFusedRK()
     * returns false without launching when no tile fits the shared-memory budget; it caches that
     * verdict on the dispatcher, so the probe and its note run at most once per run and a run never
     * mixes the two paths.
     * @param[in] plan [const StepPlan&] Stage sequence to dispatch for the current subgrid.
     * @param[in] variable_time_step [bool] `true` for the adaptive path; an adaptive plan takes the sequential path.
     */
    void executeStep( const StepPlan& plan, bool variable_time_step ) override;

   private:
    Dispatcher& dispatcher_; ///< the dispatcher the plan is dispatched against
};

/**
 * @brief Build the execution strategy selected by the run's execution mode.
 * Auto starts on the sequential path; the launch-shape autotuner may re-install a fused strategy
 * from Solver::initialize once it has measured both, and keeping sequential when `--autotune` is
 * absent is intended. Fused is always safe to select because that strategy falls back to the
 * sequential path itself when the scheme is adaptive or no tile fits.
 * @param[in] mode [ExecutionMode] The run's execution mode.
 * @param[in,out] dispatcher [Dispatcher&] The dispatcher the strategy executes against.
 * @throws std::invalid_argument When `mode` is not a known execution mode.
 * @return [std::unique_ptr<ExecutionStrategy>] The constructed strategy.
 */
std::unique_ptr<ExecutionStrategy> makeExecutionStrategy( ExecutionMode mode, Dispatcher& dispatcher );

}
