#include "core/types.hpp"
#include "backend/dispatcher_steps.hpp"
#include "backend/step_dispatch.hpp"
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
// is the one place the generated sequence is executed. The plan is dispatched
// only while solverSequence RECORDS (once per re-record); on replay the recorded
// graph/command buffer runs instead, so there is no per-iteration plan work.
void Solver::step( bool variable_time_step ) {
    const bool adaptive = variable_time_step && is_adaptive_;

    if ( !adaptive ) {
        dispatcher().solverSequence( true, [this] {
            dispatchPlan( dispatcher(), fixed_plan_ );
        } );
        return;
    }

    bool accept = false;
    do {
        dispatcher().solverSequence( false, [this] {
            dispatchPlan( dispatcher(), adaptive_plan_ );
        } );

        accept = adaptTimeStep( adaptive_power_, false );
        if ( accept )
            swapBuffers();
    } while ( !accept );
}

} // namespace PHOENIX
