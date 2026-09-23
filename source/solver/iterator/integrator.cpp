#include "core/types.hpp"
#include "solver/solver.hpp"

namespace PHOENIX {

void Solver::configureScheme( const SchemeSpec& spec ) {
    tableau_ = spec.tableau;
    is_adaptive_ = spec.adaptive;
    adaptive_power_ = spec.adaptive_power;
    fixed_plan_ = buildPlan( spec, false );
    adaptive_plan_ = buildPlan( spec, true );
    butcher_tableau_ = tableau_.format();
}

// The generic Runge-Kutta step. Every scheme is data (a SchemeSpec); this body
// is the one place the generated sequence is executed. The plan is handed to the
// execution strategy inside the solverSequence content lambda, which runs only
// while the plan RECORDS (once per re-record); on replay the recorded
// graph/command buffer runs instead, so there is no per-iteration plan work and
// no per-iteration strategy dispatch.
void Solver::step( bool variable_time_step ) {
    const bool adaptive = variable_time_step && is_adaptive_;

    if ( !adaptive ) {
        dispatcher().solverSequence( true, [this] {
            execution_strategy_->executeStep( fixed_plan_, false );
        } );
        return;
    }

    bool accept = false;
    do {
        dispatcher().solverSequence( false, [this] {
            execution_strategy_->executeStep( adaptive_plan_, true );
        } );

        accept = adaptTimeStep( adaptive_power_, false );
        if ( accept )
            swapBuffers();
    } while ( !accept );
}

} // namespace PHOENIX
