/**
 * @file heun.cpp
 * @brief Fixed-step Heun 2nd- and 3rd-order tableaus and their solver registrations.
 */

#include "solver/iterator/heun.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Heun2::Heun2( SystemParameters& system ) : Solver( system ) {
    k_max_ = 2;
    halo_size_ = 2;
    name_ = "Heun2";
    description_ = "Heun's";

    SchemeSpec spec;
    spec.tableau.order = 2;
    spec.tableau.c = { 0.0, 1.0 };
    spec.tableau.a = { {}, {}, { 1.0 } };
    spec.tableau.b = { 0.5, 0.5 };
    configureScheme( spec );
}

REGISTER_SOLVER( "Heun2", Heun2, false, "Heun2" );

Heun3::Heun3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "Heun3";
    description_ = "Heun's third-order method";

    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.c = { 0.0, 1.0 / 3.0, 2.0 / 3.0 };
    spec.tableau.a = { {}, {}, { 1.0 / 3.0 }, { 0.0, 2.0 / 3.0 } };
    spec.tableau.b = { 1.0 / 4.0, 0.0, 3.0 / 4.0 };
    configureScheme( spec );
}

REGISTER_SOLVER( "Heun3", Heun3, false, "Heun3" );

}
