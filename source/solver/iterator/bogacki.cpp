/**
 * @file bogacki.cpp
 * @brief Bogacki-Shampine 3(2) coefficient tableau and its solver registration.
 */

#include "solver/iterator/bogacki.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

BogackiShampine::BogackiShampine( SystemParameters& system ) : Solver( system ) {
    k_max_ = 4;
    halo_size_ = 4;
    name_ = "Bogacki-Shampine 3(2)";
    description_ = "Bogacki-Shampine 3(2) method for time integration.";

    configureScheme( schemeSpec( "BoSha" ) );
}

REGISTER_SOLVER( "BoSha", BogackiShampine, true, "Bogacki-Shampine 3(2)" );

}
