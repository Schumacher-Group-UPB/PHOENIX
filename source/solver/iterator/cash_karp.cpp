/**
 * @file cash_karp.cpp
 * @brief Cash-Karp 5(4) coefficient tableau and its solver registration.
 */

#include "solver/iterator/cash_karp.cuh"
#include "solver/iterator/scheme_specs.hpp"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

CashKarp::CashKarp( SystemParameters& system ) : Solver( system ) {
    k_max_ = 6;
    halo_size_ = 6;
    name_ = "Cash-Karp 5(4)";
    description_ = "Cash-Karp 5(4) order method for time integration.";

    configureScheme( schemeSpec( "CashKarp" ) );
}

REGISTER_SOLVER( "CashKarp", CashKarp, true, "Cash-Karp 5(4)" );

}
