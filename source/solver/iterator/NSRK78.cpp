/**
 * @file NSRK78.cpp
 * @brief Nullspace Runge-Kutta 13-stage 8(7) tableau and its solver registration.
 */

#include "solver/iterator/nsrk78.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

NSRK78::NSRK78( SystemParameters& system ) : Solver( system ) {
    k_max_ = 13;
    halo_size_ = 13;
    name_ = "NSRK78";
    description_ = "Nullspace RK 13-stage 8th order";

    configureScheme( schemeSpec( "NSRK78" ) );
}

REGISTER_SOLVER( "NSRK78", NSRK78, true, "Nullspace RK 13-stage 8th order" );

}
