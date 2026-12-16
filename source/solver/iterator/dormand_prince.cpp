/**
 * @file dormand_prince.cpp
 * @brief Dormand-Prince 5(4) and 8(5) tableaus and their solver registrations.
 */

#include "solver/iterator/dormand_prince.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

DormandPrince45::DormandPrince45( SystemParameters& system ) : Solver( system ) {
    k_max_ = 7;
    halo_size_ = 7;
    name_ = "Dormand–Prince 5(4)";
    description_ = "Dormand–Prince 5(4) method for time integration.";

    configureScheme( schemeSpec( "DP45" ) );
}

REGISTER_SOLVER( "DP45", DormandPrince45, true, "Dormand–Prince 5(4) method for time integration." );

DormandPrince85::DormandPrince85( SystemParameters& system ) : Solver( system ) {
    k_max_ = 12;
    halo_size_ = 12;
    name_ = "Dormand–Prince 8(5)";
    description_ = "Dormand–Prince 8(5) method for time integration.";

    configureScheme( schemeSpec( "DP85" ) );
}

REGISTER_SOLVER( "DP85", DormandPrince85, true, "Dormand–Prince 8(5) method for time integration." );

}
