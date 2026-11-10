/**
 * @file rule38.cpp
 * @brief Fixed-step 3/8-rule tableau and its solver registration.
 */

#include "solver/iterator/rule38.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Rule38::Rule38( SystemParameters& system ) : Solver( system ) {
    k_max_ = 4;
    halo_size_ = 4;
    name_ = "Rule38";
    description_ = "Third-order Runge-Kutta method (3/8 rule)";

    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.c = { 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0 };
    spec.tableau.a = { {}, {}, { 1.0 / 3.0 }, { -1.0 / 3.0, 1.0 }, { 1.0, -1.0, 1.0 } };
    spec.tableau.b = { 1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0 };
    configureScheme( spec );
}

REGISTER_SOLVER( "Rule38", Rule38, false, "Third-order Runge-Kutta method (3/8 rule)" );

}
