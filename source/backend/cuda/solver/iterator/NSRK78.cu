#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/nsrk78.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

NSRK78::NSRK78( SystemParameters& system ) : Solver( system ) {
    k_max_ = 13;
    halo_size_ = 13;
    is_adaptive_ = true;
    name_ = "NSRK78";
    description_ = "Nullspace RK 13-stage 8th order";
    tableau_.order = 8;
    tableau_.embedded_order = 7;
    tableau_.c = { 0.0, 0.001, 0.1111111111, 0.1666666667, 0.4166666667, 0.5,
                   0.8333333333, 0.1666666667, 0.6666666667, 0.76, 0.84, 1.0, 1.0 };
    tableau_.a = {
        {},
        {},
        { 1.0 / 1000.0 },
        { -491.0 / 81.0, 500.0 / 81.0 },
        { 1.0 / 24.0, 0.0, 1.0 / 8.0 },
        { 5.0 / 12.0, 0.0, -25.0 / 16.0, 25.0 / 16.0 },
        { 1.0 / 20.0, 0.0, 0.0, 1.0 / 4.0, 1.0 / 5.0 },
        { -43.0 / 180.0, 0.0, 0.0, 127.0 / 108.0, -329.0 / 135.0, 7.0 / 3.0 },
        { 27931.0 / 240300.0, 0.0, 0.0, -631.0 / 16020.0, 2459.0 / 6675.0, -3572.0 / 12015.0, 5.0 / 267.0 },
        { 26114.0 / 12015.0, 0.0, 0.0, -7480.0 / 801.0, 67264.0 / 4005.0, -30640.0 / 2403.0, 1051.0 / 1335.0, 3.0 },
        { 33096587331.0 / 17382812500.0, 0.0, 0.0, -1828977848.0 / 173828125.0, 62801809904.0 / 4345703125.0, -9389764774.0 / 869140625.0, 6380757669.0 / 8691406250.0, 98417891.0 / 19531250.0, -1692691.0 / 39062500.0 },
        { -1456295425347.0 / 2642187500000.0, 0.0, 0.0, 110740056.0 / 34765625.0, -21221682384.0 / 4345703125.0, 58859060169.0 / 13906250000.0, -177381525069.0 / 1529687500000.0, -28942485159.0 / 27812500000.0, -1272297.0 / 312500000.0, 5151.0 / 297616.0 },
        { 844300798.0 / 137013275.0, 0.0, 0.0, -9997568.0 / 206035.0, 49636624.0 / 1030175.0, -3358834871.0 / 91067470.0, -40456983.0 / 1813108.0, 495817135.0 / 16647628.0, -149375.0 / 84266.0, 7470703125.0 / 1567431866.0, 1562500000.0 / 72342361.0 },
        { -26225423.0 / 37371100.0, 0.0, 0.0, 807744.0 / 98345.0, -205584.0 / 37825.0, 5882202.0 / 1278485.0, -84543.0 / 432718.0, -223415.0 / 39338.0, -3625.0 / 6188.0, 292968750.0 / 374084711.0, 0.0, 0.0 },
    };
    tableau_.b = { 4241.0 / 88200.0, 0.0, 0.0, 0.0, 0.0, 9946.0 / 23205.0, -10449.0 / 1925.0,
                   415449.0 / 1573075.0, -2025.0 / 5096.0, 48828125.0 / 44900856.0,
                   48828125.0 / 9843561.0, 463.0 / 12600.0, 0.0 };
    // b_hat is derived from the error row the old step() used, so errorRow()
    // reproduces it exactly.
    tableau_.b_hat = {
        3799.0 / 79800.0,
        0.0, 0.0, 0.0, 0.0,
        538.0 / 1365.0,
        351.0 / 1925.0,
        4149.0 / 15575.0,
        -45.0 / 392.0,
        48828125.0 / 284372088.0,
        0.0,
        0.0,
        221.0 / 4200.0,
    };
    butcher_tableau_ = tableau_.format();
}

void NSRK78::step( bool variable_time_step ) {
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

            dispatcher().intermediateSumK<6>( tableau_.a[7] );

            dispatcher().calculateK<7>( Type::real( tableau_.c[6] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            dispatcher().intermediateSumK<7>( tableau_.a[8] );

            dispatcher().calculateK<8>( Type::real( tableau_.c[7] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            dispatcher().intermediateSumK<8>( tableau_.a[9] );

            dispatcher().calculateK<9>( Type::real( tableau_.c[8] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            dispatcher().intermediateSumK<9>( tableau_.a[10] );

            dispatcher().calculateK<10>( Type::real( tableau_.c[9] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            dispatcher().intermediateSumK<10>( tableau_.a[11] );

            dispatcher().calculateK<11>( Type::real( tableau_.c[10] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            dispatcher().intermediateSumK<11>( tableau_.a[12] );

            dispatcher().calculateK<12>( Type::real( tableau_.c[11] ), KInput::BufferWavefunction, KInput::BufferReservoir );

            dispatcher().intermediateSumK<12>( tableau_.a[13] );

            dispatcher().calculateK<13>( Type::real( tableau_.c[12] ), KInput::BufferWavefunction, KInput::BufferReservoir );
            if ( !variable_time_step ) {

                dispatcher().finalSumK<13>( tableau_.b );

            } else {

                dispatcher().intermediateSumK<13>( tableau_.b );

                dispatcher().errorK( tableau_.errorRow() );
            }
        } );

        if ( !variable_time_step )
            return;

        accept = adaptTimeStep( 1.0 / 8.0, false );

        if ( accept ) {
            swapBuffers();
        }

    } while ( !accept );
}

REGISTER_SOLVER( "NSRK78", NSRK78, true, "Nullspace RK 13-stage 8th order" );

} // namespace PHOENIX
