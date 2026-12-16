/**
 * @file heun.cpp
 * @brief Fixed-step Heun 2nd- and 3rd-order tableaus and their solver registrations.
 */

#include "solver/iterator/heun.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Heun2::Heun2( SystemParameters& system ) : Solver( system ) {
    k_max_ = 2;
    halo_size_ = 2;
    name_ = "Heun2";
    description_ = "Heun's";

    configureScheme( schemeSpec( "Heun2" ) );
}

REGISTER_SOLVER( "Heun2", Heun2, false, "Heun2" );

Heun3::Heun3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "Heun3";
    description_ = "Heun's third-order method";

    configureScheme( schemeSpec( "Heun3" ) );
}

REGISTER_SOLVER( "Heun3", Heun3, false, "Heun3" );

}
