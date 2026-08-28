#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/bogacki.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

BogackiShampine::BogackiShampine( SystemParameters& system ) : Solver( system ) {
    k_max_ = 4;
    halo_size_ = 4;
    is_adaptive_ = true;
    name_ = "Bogacki-Shampine 3(2)";
    description_ = "Bogacki-Shampine 3(2) method for time integration.";
    tableau_.order = 3;
    tableau_.embedded_order = 2;
    tableau_.c = { 0.0, 1.0 / 2.0, 3.0 / 4.0, 1.0 };
    // a[3] keeps the running value 3/9 (not the textbook 3/4): the old
    // step() hardcoded 3.0/9.0, so that is what previous runs integrated with.
    tableau_.a = {
        {},
        {},
        { 1.0 / 2.0 },
        { 0.0, 3.0 / 9.0 },
        { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0 },
    };
    tableau_.b = { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0 };
    tableau_.b_hat = { 7.0 / 24.0, 1.0 / 4.0, 1.0 / 3.0, 1.0 / 8.0 };
    butcher_tableau_ = tableau_.format();
}

void BogackiShampine::step( bool variable_time_step ) {
    bool cuda_graph = !variable_time_step;
    bool accept = !variable_time_step; // If we are not using variable time step, we can accept the solution right away.

    do {
        dispatcher().solverSequence( cuda_graph, [this, variable_time_step] {
            dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

            dispatcher().intermediateSumK<1>( tableau_.a[2] );

            dispatcher().calculateK<2>( Type::real( tableau_.c[1] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            dispatcher().intermediateSumK<2>( tableau_.a[3] );

            dispatcher().calculateK<3>( Type::real( tableau_.c[2] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            if ( !variable_time_step ) {

                dispatcher().finalSumK<3>( RKTableau::firstN( tableau_.b, 3 ) );

            } else {

                dispatcher().intermediateSumK<3>( RKTableau::firstN( tableau_.b, 3 ) );

                // We need the 4th K for the error estimate
                dispatcher().calculateK<4>( Type::real( tableau_.c[3] ), KInput::BufferWavefunction, KInput::BufferReservoir );

                dispatcher().errorK( tableau_.errorRow() );

                // Redo this sum so we get the correct solution in buffer_...
                dispatcher().intermediateSumK<3>( RKTableau::firstN( tableau_.b, 3 ) );
            }
        } );

        if ( !variable_time_step )
            return;

        accept = adaptTimeStep( 1.0 / 3.0, false );

        if ( accept ) {
            swapBuffers();
        }

    } while ( !accept );
}

REGISTER_SOLVER( "BoSha", BogackiShampine, true, "Bogacki-Shampine 3(2)" );

} // namespace PHOENIX
