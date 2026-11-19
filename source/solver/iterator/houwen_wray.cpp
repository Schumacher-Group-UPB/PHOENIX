/**
 * @file houwen_wray.cpp
 * @brief Fixed-step van der Houwen/Wray 3rd-order tableau and its solver registration.
 */

#include "solver/iterator/houwen_wray.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

HouwenWray::HouwenWray( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "HouwenWray";
    description_ = "Van der Houwen's/Wray's third-order method";

    configureScheme( schemeSpec( "HW" ) );
}

REGISTER_SOLVER( "HW", HouwenWray, false, "Houwen-Wray" );

}
