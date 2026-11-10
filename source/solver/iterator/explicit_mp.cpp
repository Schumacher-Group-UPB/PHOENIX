/**
 * @file explicit_mp.cpp
 * @brief Fixed-step midpoint Runge-Kutta tableau and its solver registration.
 */

#include "solver/iterator/midpoint.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

MidPoint::MidPoint( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "MidPoint";
    description_ = "MidPoint integration";

    SchemeSpec spec;
    spec.tableau.order = 2;
    spec.tableau.c = { 0.0, 0.5 };
    spec.tableau.a = { {}, {}, { 0.5 } };
    spec.tableau.b = { 0.0, 1.0 };
    configureScheme( spec );
}

REGISTER_SOLVER( "MP", MidPoint, false, "MidPoint" );

}
