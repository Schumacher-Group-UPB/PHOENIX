/**
 * @file ralston.cpp
 * @brief Fixed-step Ralston 2nd-, 3rd- and 4th-order tableaus and their registrations.
 */

#include "solver/iterator/ralston.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Ralston::Ralston( SystemParameters& system ) : Solver( system ) {
    k_max_ = 2;
    halo_size_ = 2;
    name_ = "Ralston";
    description_ = "Ralston 2nd order method for time integration.";

    configureScheme( schemeSpec( "Ralston" ) );
}

REGISTER_SOLVER( "Ralston", Ralston, false, "Ralston 2nd order method for time integration." );

Ralston3::Ralston3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    name_ = "Ralston 3";
    description_ = "Ralston 3rd order method for time integration.";

    configureScheme( schemeSpec( "Ralston3" ) );
}

REGISTER_SOLVER( "Ralston3", Ralston3, false, "Ralston 3rd order method for time integration." );

Ralston4::Ralston4( SystemParameters& system ) : Solver( system ) {
    k_max_ = 4;
    halo_size_ = 4;
    name_ = "Ralston 4";
    description_ = "Ralston 4th order method for time integration.";

    configureScheme( schemeSpec( "Ralston4" ) );
}

REGISTER_SOLVER( "Ralston4", Ralston4, false, "Ralston 4th order method for time integration." );

}
