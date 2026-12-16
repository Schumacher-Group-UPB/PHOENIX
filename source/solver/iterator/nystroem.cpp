/**
 * @file nystroem.cpp
 * @brief Fixed-step Nystroem 5th-order tableau and its solver registration.
 */

#include "solver/iterator/nystroem.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Nystroem::Nystroem( SystemParameters& system ) : Solver( system ) {
    k_max_ = 6;
    halo_size_ = 6;
    name_ = "Nystroem";
    description_ = "Nystroem's fifth-order method";

    configureScheme( schemeSpec( "Nystroem" ) );
}

REGISTER_SOLVER( "Nystroem", Nystroem, false, "Nystroem's fifth-order method" );

}
