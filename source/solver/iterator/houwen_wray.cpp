/**
 * @file houwen_wray.cpp
 * @brief Fixed-step van der Houwen/Wray 3rd-order tableau and its solver registration.
 */

#include "solver/iterator/houwen_wray.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

HouwenWray::HouwenWray( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "HouwenWray";
    description_ = "Van der Houwen's/Wray's third-order method";

    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.c = { 0.0, 8.0 / 15.0, 2.0 / 3.0 };
    spec.tableau.a = { {}, {}, { 8.0 / 15.0 }, { 1.0 / 4.0, 5.0 / 12.0 } };
    spec.tableau.b = { 1.0 / 4.0, 0.0, 3.0 / 4.0 };
    configureScheme( spec );
}

REGISTER_SOLVER( "HW", HouwenWray, false, "Houwen-Wray" );

}
