/**
 * @file SSPRK3.cpp
 * @brief Strong-stability-preserving 3rd-order tableau and its solver registration.
 */

#include "solver/iterator/ssprk3.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

SSPRK3::SSPRK3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "SSPRK3";
    description_ = "Strong Stability Preserving Runge Kutta 3";

    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.c = { 0.0, 1.0, 1.0 };
    spec.tableau.a = { {}, {}, { 1.0 }, { 1.0 / 4.0, 1.0 / 4.0 } };
    spec.tableau.b = { 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0 };
    configureScheme( spec );
}

REGISTER_SOLVER( "SSPRK3", SSPRK3, false, "Strong Stability Preserving Runge Kutta 3" );

}
