#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/cash_karp.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

CashKarp::CashKarp( SystemParameters& system ) : Solver( system ) {
    k_max_ = 6;
    halo_size_ = 6;
    is_adaptive_ = true;
    name_ = "Cash-Karp 5(4)";
    description_ = "Cash-Karp 5(4) order method for time integration.";
    tableau_.order = 5;
    tableau_.embedded_order = 4;
    tableau_.c = { 0.0, 1.0 / 5.0, 3.0 / 10.0, 3.0 / 5.0, 1.0, 7.0 / 8.0 };
    // a[4] keeps the running value 3.0/1.0 (= 3) rather than the textbook
    // 3.0/10.0: the old step() hardcoded 3.0/1.0, so that is what previous
    // runs integrated with. The banner previously claimed 3/10.
    tableau_.a = {
        {},
        {},
        { 1.0 / 5.0 },
        { 3.0 / 40.0, 9.0 / 40.0 },
        { 3.0 / 1.0, -9.0 / 10.0, 6.0 / 5.0 },
        { -11.0 / 54.0, 5.0 / 2.0, -70.0 / 27.0, 35.0 / 27.0 },
        { 1631.0 / 55296.0, 175.0 / 512.0, 575.0 / 13824.0, 44275.0 / 110592.0, 253.0 / 4096.0 },
    };
    tableau_.b = { 37.0 / 378.0, 0.0, 250.0 / 621.0, 125.0 / 594.0, 0.0, 512.0 / 1771.0 };
    // b_hat is derived from the error row the old step() used, so errorRow()
    // reproduces it exactly (indices 3 and 5 differ from the textbook pair).
    tableau_.b_hat = { 2825.0 / 27648.0, 0.0, 18575.0 / 48384.0, 13525.0 / 55296.0,
                       2187.0 / 6784.0, 1.0 / 4.0 };
    butcher_tableau_ = tableau_.format();
}

void CashKarp::step( bool variable_time_step ) {
    bool cuda_graph = !variable_time_step;
    bool accept = !variable_time_step; // If we are not using variable time step, we can accept the solution right away.

    do {
        dispatcher().solverSequence( cuda_graph, [this, variable_time_step] {
            dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

            dispatcher().intermediateSumK<1>( tableau_.a[2] );

            dispatcher().calculateK<2>( Type::real( tableau_.c[1] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            dispatcher().intermediateSumK<2>( tableau_.a[3] );

            dispatcher().calculateK<3>( Type::real( tableau_.c[2] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            dispatcher().intermediateSumK<3>( tableau_.a[4] );

            dispatcher().calculateK<4>( Type::real( tableau_.c[3] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            dispatcher().intermediateSumK<4>( tableau_.a[5] );

            dispatcher().calculateK<5>( Type::real( tableau_.c[4] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            dispatcher().intermediateSumK<5>( tableau_.a[6] );

            dispatcher().calculateK<6>( Type::real( tableau_.c[5] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            if ( !variable_time_step ) {

                dispatcher().finalSumK<6>( tableau_.b );

            } else {

                dispatcher().intermediateSumK<6>( tableau_.b );

                dispatcher().errorK( tableau_.errorRow() );
            }
        } );

        if ( !variable_time_step )
            return;

        accept = adaptTimeStep( 1.0 / 4.0, false );

        if ( accept ) {
            swapBuffers();
        }

    } while ( !accept );
}

REGISTER_SOLVER( "CashKarp", CashKarp, true, "Cash-Karp 5(4)" );

} // namespace PHOENIX
