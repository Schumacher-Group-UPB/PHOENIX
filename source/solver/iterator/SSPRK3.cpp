/**
 * @file SSPRK3.cpp
 * @brief Strong-stability-preserving 3rd-order tableau and its solver registration.
 */

#include "solver/iterator/ssprk3.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

SSPRK3::SSPRK3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "SSPRK3";
    description_ = "Strong Stability Preserving Runge Kutta 3";

    configureScheme( schemeSpec( "SSPRK3" ) );
}

REGISTER_SOLVER( "SSPRK3", SSPRK3, false, "Strong Stability Preserving Runge Kutta 3" );

}
