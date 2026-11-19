/**
 * @file fehlberg.cpp
 * @brief Fehlberg 2(1) and 5(4) tableaus and their solver registrations.
 */

#include "solver/iterator/fehlberg.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Fehlberg2::Fehlberg2( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "Fehlberg 2(1)";
    description_ = "Fehlberg 2(1) order method for time integration.";

    SchemeSpec spec;
    spec.tableau.order = 2;
    spec.tableau.embedded_order = 1;
    spec.tableau.c = { 0.0, 1.0 / 2.0, 1.0 };
    spec.tableau.a = { {}, {}, { 1.0 / 2.0 }, { 1.0 / 256.0, 255.0 / 256.0 } };
    spec.tableau.b = { 1.0 / 512.0, 255.0 / 256.0, 1.0 / 512.0 };
    spec.tableau.b_hat = { 1.0 / 256.0, 255.0 / 256.0, 0.0 };
    spec.shape = EmbeddedShape::NoExtraStage;
    spec.adaptive = true;
    spec.adaptive_power = 1.0 / 4.0;
    configureScheme( spec );
}

REGISTER_SOLVER( "Fehlberg2", Fehlberg2, true, "Fehlberg 2(1) order method for time integration." );

Fehlberg5::Fehlberg5( SystemParameters& system ) : Solver( system ) {
    k_max_ = 6;
    halo_size_ = 6;
    name_ = "Fehlberg 5(4)";
    description_ = "Fehlberg 5(4) order method for time integration.";

    SchemeSpec spec;
    spec.tableau.order = 5;
    spec.tableau.embedded_order = 4;
    spec.tableau.c = { 0.0, 1.0 / 4.0, 3.0 / 8.0, 12.0 / 13.0, 1.0, 1.0 / 2.0 };
    spec.tableau.a = {
        {},
        {},
        { 1.0 / 4.0 },
        { 3.0 / 32.0, 9.0 / 32.0 },
        { 1932.0 / 2197.0, -7200.0 / 2197.0, 7296.0 / 2197.0 },
        { 439.0 / 216.0, -8.0, 3680.0 / 513.0, -845.0 / 4104.0 },
        { -8.0 / 27.0, 2.0, -3544.0 / 2565.0, 1859.0 / 4104.0, -11.0 / 40.0 },
    };
    spec.tableau.b = { 16.0 / 135.0, 0.0, 6656.0 / 12825.0, 28561.0 / 56430.0, -9.0 / 50.0, 2.0 / 55.0 };
    spec.tableau.b_hat = { 25.0 / 216.0, 0.0, 1408.0 / 2565.0, 2197.0 / 4104.0, -1.0 / 5.0, 0.0 };
    spec.shape = EmbeddedShape::NoExtraStage;
    spec.adaptive = true;
    spec.adaptive_power = 1.0 / 4.0;
    configureScheme( spec );
}

REGISTER_SOLVER( "Fehlberg5", Fehlberg5, true, "Fehlberg 5(4) order method for time integration." );

}
