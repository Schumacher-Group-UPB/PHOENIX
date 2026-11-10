/**
 * @file nystroem.cpp
 * @brief Fixed-step Nystroem 5th-order tableau and its solver registration.
 */

#include "solver/iterator/nystroem.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Nystroem::Nystroem( SystemParameters& system ) : Solver( system ) {
    k_max_ = 6;
    halo_size_ = 6;
    name_ = "Nystroem";
    description_ = "Nystroem's fifth-order method";

    SchemeSpec spec;
    spec.tableau.order = 5;
    spec.tableau.c = { 0.0, 1.0 / 3.0, 2.0 / 5.0, 1.0, 2.0 / 3.0, 4.0 / 5.0 };
    spec.tableau.a = {
        {},
        {},
        { 1.0 / 3.0 },
        { 4.0 / 25.0, 6.0 / 25.0 },
        { 1.0 / 4.0, -3.0, 15.0 / 4.0 },
        { 2.0 / 27.0, 10.0 / 9.0, -50.0 / 81.0, 8.0 / 81.0 },
        { 2.0 / 25.0, 12.0 / 25.0, 2.0 / 15.0, 8.0 / 75.0 },
    };
    spec.tableau.b = { 23.0 / 192.0, 0.0, 125.0 / 192.0, 0.0, -27.0 / 64.0, 125.0 / 192.0 };
    configureScheme( spec );
}

REGISTER_SOLVER( "Nystroem", Nystroem, false, "Nystroem's fifth-order method" );

}
