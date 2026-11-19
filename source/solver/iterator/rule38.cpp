/**
 * @file rule38.cpp
 * @brief Fixed-step 3/8-rule tableau and its solver registration.
 */

#include "solver/iterator/rule38.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Rule38::Rule38( SystemParameters& system ) : Solver( system ) {
    k_max_ = 4;
    halo_size_ = 4;
    name_ = "Rule38";
    description_ = "Third-order Runge-Kutta method (3/8 rule)";

    configureScheme( schemeSpec( "Rule38" ) );
}

REGISTER_SOLVER( "Rule38", Rule38, false, "Third-order Runge-Kutta method (3/8 rule)" );

}
