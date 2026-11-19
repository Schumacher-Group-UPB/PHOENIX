/**
 * @file bogacki.cpp
 * @brief Bogacki-Shampine 3(2) coefficient tableau and its solver registration.
 */

#include "solver/iterator/bogacki.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

BogackiShampine::BogackiShampine( SystemParameters& system ) : Solver( system ) {
    k_max_ = 4;
    halo_size_ = 4;
    name_ = "Bogacki-Shampine 3(2)";
    description_ = "Bogacki-Shampine 3(2) method for time integration.";

    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.embedded_order = 2;
    spec.tableau.c = { 0.0, 1.0 / 2.0, 3.0 / 4.0, 1.0 };
    spec.tableau.a = {
        {},
        {},
        { 1.0 / 2.0 },
        { 0.0, 3.0 / 4.0 },
        { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0 },
    };
    spec.tableau.b = { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0 };
    spec.tableau.b_hat = { 7.0 / 24.0, 1.0 / 4.0, 1.0 / 3.0, 1.0 / 8.0 };
    spec.shape = EmbeddedShape::ExtraStage;
    spec.adaptive = true;
    spec.adaptive_power = 1.0 / 3.0;
    configureScheme( spec );
}

REGISTER_SOLVER( "BoSha", BogackiShampine, true, "Bogacki-Shampine 3(2)" );

}
