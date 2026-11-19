/**
 * @file explicit_mp.cpp
 * @brief Fixed-step midpoint Runge-Kutta tableau and its solver registration.
 */

#include "solver/iterator/midpoint.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

MidPoint::MidPoint( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "MidPoint";
    description_ = "MidPoint integration";

    configureScheme( schemeSpec( "MP" ) );
}

REGISTER_SOLVER( "MP", MidPoint, false, "MidPoint" );

}
