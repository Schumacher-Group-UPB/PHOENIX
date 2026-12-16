/**
 * @file fehlberg.cpp
 * @brief Fehlberg 2(1) and 5(4) tableaus and their solver registrations.
 */

#include "solver/iterator/fehlberg.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Fehlberg2::Fehlberg2( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "Fehlberg 2(1)";
    description_ = "Fehlberg 2(1) order method for time integration.";

    configureScheme( schemeSpec( "Fehlberg2" ) );
}

REGISTER_SOLVER( "Fehlberg2", Fehlberg2, true, "Fehlberg 2(1) order method for time integration." );

Fehlberg5::Fehlberg5( SystemParameters& system ) : Solver( system ) {
    k_max_ = 6;
    halo_size_ = 6;
    name_ = "Fehlberg 5(4)";
    description_ = "Fehlberg 5(4) order method for time integration.";

    configureScheme( schemeSpec( "Fehlberg5" ) );
}

REGISTER_SOLVER( "Fehlberg5", Fehlberg5, true, "Fehlberg 5(4) order method for time integration." );

}
