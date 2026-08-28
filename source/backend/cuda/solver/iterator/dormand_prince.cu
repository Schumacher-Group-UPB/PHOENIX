#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/dormand_prince.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

// MARK: DormandPrince45

DormandPrince45::DormandPrince45( SystemParameters& system ) : Solver( system ) {
    k_max_ = 7;
    halo_size_ = 7;
    is_adaptive_ = true;
    name_ = "Dormand–Prince 5(4)";
    description_ = "Dormand–Prince 5(4) method for time integration.";
    tableau_.order = 5;
    tableau_.embedded_order = 4;
    tableau_.c = { 0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0 };
    tableau_.a = {
        {},
        {},
        { 1.0 / 5.0 },
        { 3.0 / 40.0, 9.0 / 40.0 },
        { 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0 },
        { 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0 },
        { 9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0 },
        { 35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0 },
    };
    tableau_.b = { 35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0 };
    tableau_.b_hat = { 5179.0 / 57600.0, 0.0, 7571.0 / 16695.0, 393.0 / 640.0,
                       92097.0 / 339200.0, 187.0 / 2100.0, 1.0 / 40.0 };
    butcher_tableau_ = tableau_.format();
}

void DormandPrince45::step( bool variable_time_step ) {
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

                dispatcher().finalSumK<6>( RKTableau::firstN( tableau_.b, 6 ) );

            } else {

                dispatcher().intermediateSumK<6>( RKTableau::firstN( tableau_.b, 6 ) );

                // For DP, we need the 7th k
                dispatcher().calculateK<7>( Type::real( tableau_.c[6] ), KInput::BufferWavefunction, KInput::BufferReservoir );

                dispatcher().errorK( tableau_.errorRow() );

                // Redo this sum so we get the correct solution in buffer_...
                dispatcher().intermediateSumK<6>( RKTableau::firstN( tableau_.b, 6 ) );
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

REGISTER_SOLVER( "DP45", DormandPrince45, true, "Dormand–Prince 5(4) method for time integration." );

// MARK: DormandPrince85

DormandPrince85::DormandPrince85( SystemParameters& system ) : Solver( system ) {
    k_max_ = 12;
    halo_size_ = 12;
    is_adaptive_ = true;
    name_ = "Dormand–Prince 8(5)";
    description_ = "Dormand–Prince 8(5) method for time integration.";
    tableau_.order = 8;
    tableau_.embedded_order = 5;
    tableau_.c = { 0.0, 0.05260015196, 0.07890022794, 0.1183503419, 0.2816496581,
                   0.3333333333, 0.25, 0.3076923077, 0.6512820513, 0.6,
                   0.8571428571, 1.0 };
    tableau_.a = {
        {},
        {},
        { 5.260015195876773e-2 },
        { 1.9725056984537899e-2, 5.9175170953613698e-2 },
        { 2.9587585476806849e-2, 0.0, 8.8762756430420548e-2 },
        { 2.4136513415926669e-1, 0.0, -8.8454947932828610e-1, 9.2483400326179200e-1 },
        { 3.7037037037037037e-2, 0.0, 0.0, 1.7082860872947387e-1, 1.2546768756682243e-1 },
        { 3.7109375e-2, 0.0, 0.0, 1.7025221101954404e-1, 6.0216538980455961e-2, -1.7578125e-2 },
        { 3.7092000118504793e-2, 0.0, 0.0, 1.7038392571223999e-1, 1.0726203044637328e-1, -1.5319437748624402e-2, 8.2737891638140229e-3 },
        { 6.2411095871607572e-1, 0.0, 0.0, -3.3608926294469413e+0, -8.6821934684172601e-1, 2.7592099699446708e+1, 2.0154067550477893e+1, -4.3489884181069959e+1 },
        { 4.7766253643826437e-1, 0.0, 0.0, -2.4881146199716676e+0, -5.9029082683684300e-1, 2.1230051448181194e+1, 1.5279233632882424e+1, -3.3288210968984863e+1, -2.0331201708508626e-2 },
        { -9.3714243008598733e-1, 0.0, 0.0, 5.1863724288440637e+0, 1.0914373489967296e+0, -8.1497870107469261e+0, -1.8520065659996960e+1, 2.2739487099350504e+1, 2.4936055526796524e+0, -3.0467644718982195e+0 },
        { 2.2733101475165382e+0, 0.0, 0.0, -1.0534495466737250e+1, -2.0008720582248625e+0, -1.7958931863118799e+1, 2.7948884529419960e+1, -2.8589982771350237e+0, -8.8728569335306295e+0, 1.2360567175794303e+1, 6.4339274601576353e-1 },
    };
    tableau_.b = { 5.4293734116568762e-2, 0.0, 0.0, 0.0, 0.0, 4.4503128927524089e+0,
                   1.8915178993145004e+0, -5.8012039600105848e+0, 3.1116436695781989e-1,
                   -1.5216094966251608e-1, 2.0136540080403035e-1, 4.4710615727772591e-2 };
    // b_hat is derived from the error row the old step() used, so errorRow()
    // reproduces it exactly.
    tableau_.b_hat = {
        5.4293734116568762e-2 - 4.1173689122373888e-2,
        0.0, 0.0, 0.0, 0.0,
        4.4503128927524089e+0 - 5.6754693391286133e+0,
        1.8915178993145004e+0 - 2.3872768489717506e+0,
        -5.8012039600105848e+0 - ( -7.4655811424655713e+0 ),
        3.1116436695781989e-1 - 6.6149321570779360e-1,
        -1.5216094966251608e-1 - ( -4.8634006837553356e-1 ),
        2.0136540080403035e-1 - 1.1944219431891464e-1,
        4.4710615727772591e-2 - 6.7065923591658886e-2,
    };
    butcher_tableau_ = tableau_.format();
}

void DormandPrince85::step( bool variable_time_step ) {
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

            if ( !variable_time_step ) {

                dispatcher().finalSumK<12>( tableau_.b );

            } else {

                dispatcher().intermediateSumK<12>( tableau_.b );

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

REGISTER_SOLVER( "DP85", DormandPrince85, true, "Dormand–Prince 8(5) method for time integration." );

} // namespace PHOENIX
