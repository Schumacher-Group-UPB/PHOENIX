/**
 * @file runge_kutta.cpp
 * @brief Classic fixed-step Runge-Kutta 3rd- and 4th-order tableaus and their registrations.
 */

#include "solver/iterator/runge_kutta.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

RungeKutta3::RungeKutta3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "Runge-Kutta 3";
    description_ = "Runge-Kutta 3th order method for time integration.";

    configureScheme( schemeSpec( "RK3" ) );
}

REGISTER_SOLVER( "RK3", RungeKutta3, false, "Runge-Kutta 3" );

RungeKutta4::RungeKutta4( SystemParameters& system ) : Solver( system ) {
    k_max_ = 4;
    halo_size_ = 4;
    name_ = "Runge-Kutta 4";
    description_ = "Runge-Kutta 4th order method for time integration.";

    configureScheme( schemeSpec( "RK4" ) );
}

REGISTER_SOLVER( "RK4", RungeKutta4, false, "Runge-Kutta 4" );

}
