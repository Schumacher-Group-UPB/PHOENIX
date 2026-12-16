/**
 * @file newton.cpp
 * @brief Fixed-step first-order Euler tableau and its solver registration.
 */

#include "solver/iterator/newton.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Newton::Newton( SystemParameters& system ) : Solver( system ) {
    k_max_ = 1;
    halo_size_ = 1;
    name_ = "Newton";
    description_ = "Newton's method";

    configureScheme( schemeSpec( "Newton" ) );
}

REGISTER_SOLVER( "Newton", Newton, false, "Newton" );

}
