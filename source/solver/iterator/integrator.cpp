/**
 * @file integrator.cpp
 * @brief Scheme installation and the generic generated-plan Runge-Kutta step for Solver.
 */

#include <algorithm>
#include <optional>
#include "backend/dispatcher_steps.hpp"
#include "core/types.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "solver/solver.hpp"
#include "system/definition/active_system.hpp"

namespace PHOENIX {

void Solver::configureScheme( const SchemeSpec& spec ) {
    spec.tableau.validate( name_ );
    tableau_ = spec.tableau;
    is_adaptive_ = spec.adaptive;
    adaptive_power_ = spec.adaptive_power > 0.0 ? spec.adaptive_power
                                                : 1.0 / double( spec.tableau.embedded_order + 1 );
    fixed_plan_ = buildPlan( spec, false );
    adaptive_plan_ = buildPlan( spec, true );
    butcher_tableau_ = tableau_.format();
}

void Solver::resolveSchemeTimestep() {
    if ( tableau_.stages() == 0 ) return;

    kinetic_omega_ = system.kineticOmegaMax();
    if ( !kinetic_omega_ && System::activeDocument().stability_omega.empty() ) {
        PHOENIX::print::debug( "Scheme-aware timestep skipped: the system declares no m_eff_scaled / "
                               "one_over_h_bar_s, so the kinetic frequency is unknown." );
        return;
    }
    limitTimestep( 0.0, true );
}

void Solver::limitTimestep( double omega_nl, bool announce ) {
    if ( tableau_.stages() == 0 ) return;

    const double omega_kin = kinetic_omega_ ? double( *kinetic_omega_ ) : 0.0;
    const double omega     = omega_kin + omega_nl;
    if ( !( omega > 0.0 ) ) return;

    const double y_lim     = tableau_.imaginaryStabilityLimit();
    const double dt_stable = tableau_.stableTimestep( omega, kStabilitySafety );

    if ( !system.dt_max_explicit && dt_stable < double( system.dt_max ) ) {
        system.dt_max = Type::real( dt_stable );
        if ( system.use_adaptive_timestep && system.p.dt > system.dt_max ) system.p.dt = system.dt_max;
    }

    const std::string basis = "the kinetic term reaches omega = " + CLIO::to_str( omega_kin )
                            + ( omega_nl > 0.0 ? " and the nonlinear term adds " + CLIO::to_str( omega_nl ) : std::string() );

    if ( system.do_overwrite_dt ) {
        if ( dt_stable < double( system.p.dt ) ) {
            const Type::real old_dt = system.base_dt;
            const Type::real previous = system.p.dt;
            system.p.dt    = Type::real( dt_stable );
            system.base_dt = Type::real( dt_stable );
            for ( auto& entry : system.dt_schedule )
                if ( entry.second == old_dt ) entry.second = system.base_dt;
            if ( !announce ) {
                if ( !dt_before_nonlinear_ ) dt_before_nonlinear_ = previous;
            } else {
                PHOENIX::print::info( "Default dt lowered from " + CLIO::to_str( previous )
                                      + " to " + CLIO::to_str( dt_stable ) + ": " + name_
                                      + " is stable on the imaginary axis up to y = " + CLIO::to_str( y_lim )
                                      + ", and " + basis
                                      + " (dt = " + CLIO::to_str( kStabilitySafety ) + " * y_lim / omega)." );
            }
        }
    } else if ( double( system.p.dt ) * omega > y_lim && omega > 1.1 * stability_warned_omega_ ) {
        stability_warned_omega_ = omega;
        PHOENIX::print::warn( "dt = " + CLIO::to_str( system.p.dt ) + " exceeds the stability limit of " + name_
                              + " (dt * omega = " + CLIO::to_str( double( system.p.dt ) * omega )
                              + " > y_lim = " + CLIO::to_str( y_lim ) + "; " + basis + "); the run is likely to diverge. "
                              + "A stable step is dt <= " + CLIO::to_str( dt_stable ) + "." );
    }
}

void Solver::step( bool variable_time_step ) {
    const bool adaptive = system.use_adaptive_timestep && is_adaptive_;

    if ( !adaptive ) {
        if ( recorded_adaptive_ ) {
            recorded_adaptive_ = false;
            parameters_are_dirty.store( true );
        }
        dispatcher().solverSequence( [this] {
            execution_strategy_->executeStep( fixed_plan_, false );
        } );
        return;
    }

    if ( !recorded_adaptive_ ) {
        recorded_adaptive_ = true;
        parameters_are_dirty.store( true );
    }

    bool accept = false;
    do {
        step_dt_ = system.p.dt;
        dispatcher().solverSequence( [this] {
            execution_strategy_->executeStep( adaptive_plan_, true );
            dispatcher().reduceErrorNorms();
        } );

        accept = !variable_time_step || adaptTimeStep( adaptive_power_, false );
        if ( accept )
            dispatcher().commitCandidate();
    } while ( !accept );
}

}
