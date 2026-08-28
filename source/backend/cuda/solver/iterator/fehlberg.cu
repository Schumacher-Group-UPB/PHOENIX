#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/fehlberg.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

// MARK: Fehlberg2

Fehlberg2::Fehlberg2( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    is_adaptive_ = true;
    name_ = "Fehlberg 2(1)";
    description_ = "Fehlberg 2(1) order method for time integration.";
    tableau_.order = 2;
    tableau_.embedded_order = 1;
    tableau_.c = { 0.0, 1.0 / 2.0, 1.0 };
    tableau_.a = { {}, {}, { 1.0 / 2.0 }, { 1.0 / 256.0, 255.0 / 256.0 } };
    tableau_.b = { 1.0 / 512.0, 255.0 / 256.0, 1.0 / 512.0 };
    tableau_.b_hat = { 1.0 / 256.0, 255.0 / 256.0, 0.0 };
    butcher_tableau_ = tableau_.format();
}

void Fehlberg2::step( bool variable_time_step ) {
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

                dispatcher().finalSumK<3>( tableau_.b );

            } else {

                dispatcher().intermediateSumK<3>( tableau_.b );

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

REGISTER_SOLVER( "Fehlberg2", Fehlberg2, true, "Fehlberg 2(1) order method for time integration." );

// MARK: Fehlberg5

Fehlberg5::Fehlberg5( SystemParameters& system ) : Solver( system ) {
    k_max_ = 6;
    halo_size_ = 6;
    is_adaptive_ = true;
    name_ = "Fehlberg 2(1)";
    description_ = "Fehlberg 2(1) order method for time integration.";
    tableau_.order = 5;
    tableau_.embedded_order = 4;
    tableau_.c = { 0.0, 1.0 / 4.0, 3.0 / 8.0, 12.0 / 13.0, 1.0, 1.0 / 2.0 };
    // a[4] keeps the running value +7296/2197 (the old step() had it positive;
    // the old banner printed -7296/2197).
    tableau_.a = {
        {},
        {},
        { 1.0 / 4.0 },
        { 3.0 / 32.0, 9.0 / 32.0 },
        { 1932.0 / 2197.0, -7200.0 / 2197.0, 7296.0 / 2197.0 },
        { 439.0 / 216.0, -8.0, 3680.0 / 513.0, -845.0 / 4104.0 },
        { -8.0 / 27.0, 2.0, -3544.0 / 2565.0, 1859.0 / 4104.0, -11.0 / 40.0 },
    };
    tableau_.b = { 16.0 / 135.0, 0.0, 6656.0 / 12825.0, 28561.0 / 56430.0, -9.0 / 50.0, 2.0 / 55.0 };
    tableau_.b_hat = { 25.0 / 216.0, 0.0, 1408.0 / 2565.0, 2197.0 / 4104.0, 1.0 / 5.0, 0.0 };
    butcher_tableau_ = tableau_.format();
}

void Fehlberg5::step( bool variable_time_step ) {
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

REGISTER_SOLVER( "Fehlberg5", Fehlberg5, true, "Fehlberg 5(4) order method for time integration." );

} // namespace PHOENIX
