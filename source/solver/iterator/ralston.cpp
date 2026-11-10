/**
 * @file ralston.cpp
 * @brief Fixed-step Ralston 2nd-, 3rd- and 4th-order tableaus and their registrations.
 */

#include "solver/iterator/ralston.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Ralston::Ralston( SystemParameters& system ) : Solver( system ) {
    k_max_ = 2;
    halo_size_ = 2;
    name_ = "Ralston";
    description_ = "Ralston 2nd order method for time integration.";

    SchemeSpec spec;
    spec.tableau.order = 2;
    spec.tableau.c = { 0.0, 2.0 / 3.0 };
    spec.tableau.a = { {}, {}, { 2.0 / 3.0 } };
    spec.tableau.b = { 1.0 / 4.0, 3.0 / 4.0 };
    configureScheme( spec );
}

REGISTER_SOLVER( "Ralston", Ralston, false, "Ralston 2nd order method for time integration." );

Ralston3::Ralston3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "Ralston 3";
    description_ = "Ralston 3rd order method for time integration.";

    SchemeSpec spec;
    spec.tableau.order = 3;
    spec.tableau.c = { 0.0, 1.0 / 2.0, 3.0 / 4.0 };
    spec.tableau.a = { {}, {}, { 1.0 / 2.0 }, { 0.0, 3.0 / 4.0 } };
    spec.tableau.b = { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0 };
    configureScheme( spec );
}

REGISTER_SOLVER( "Ralston3", Ralston3, false, "Ralston 3rd order method for time integration." );

Ralston4::Ralston4( SystemParameters& system ) : Solver( system ) {
    k_max_ = 4;
    halo_size_ = 4;
    name_ = "Ralston 4";
    description_ = "Ralston 4th order method for time integration.";

    SchemeSpec spec;
    spec.tableau.order = 4;
    spec.tableau.c = { 0.0, 0.4, 0.51823725421, 0.51823725421 };
    spec.tableau.a = {
        {},
        {},
        { 0.4 },
        { 0.29697760924, 0.15875964497 },
        { 0.21810038822, -3.05096514869, 3.83286476047 },
    };
    spec.tableau.b = { 0.17476028226, -0.55148066287, 1.2055355994, 0.17118478122 };
    configureScheme( spec );
}

REGISTER_SOLVER( "Ralston4", Ralston4, false, "Ralston 4th order method for time integration." );

}
