#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/runge_kutta.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

// MARK: RK3

RungeKutta3::RungeKutta3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    is_adaptive_ = false;
    name_ = "Runge-Kutta 3";
    description_ = "Runge-Kutta 3th order method for time integration.";
    tableau_.order = 3;
    tableau_.c = { 0.0, 0.5, 1.0 };
    tableau_.a = { {}, {}, { 0.5 }, { -1.0, 2.0 } }; // a[1] = stage 1 (no sum)
    tableau_.b = { 1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0 };
    butcher_tableau_ = tableau_.format();
}

void RungeKutta3::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1>( tableau_.a[2] );

        dispatcher().calculateK<2>( Type::real( tableau_.c[1] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().intermediateSumK<2>( tableau_.a[3] );

        dispatcher().calculateK<3>( Type::real( tableau_.c[2] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<3>( tableau_.b );
    } );
}

REGISTER_SOLVER( "RK3", RungeKutta3, false, "Runge-Kutta 3" );

// MARK: RK4

RungeKutta4::RungeKutta4( SystemParameters& system ) : Solver( system ) {
    k_max_ = 4;
    halo_size_ = 4;
    is_adaptive_ = false;
    name_ = "Runge-Kutta 4";
    description_ = "Runge-Kutta 4th order method for time integration.";
    tableau_.order = 4;
    tableau_.c = { 0.0, 0.5, 0.5, 1.0 };
    tableau_.a = { {}, {}, { 0.5 }, { 0.0, 0.5 }, { 0.0, 0.0, 1.0 } };
    tableau_.b = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
    butcher_tableau_ = tableau_.format();
}

void RungeKutta4::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1>( tableau_.a[2] );

        dispatcher().calculateK<2>( Type::real( tableau_.c[1] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().intermediateSumK<2>( tableau_.a[3] );

        dispatcher().calculateK<3>( Type::real( tableau_.c[2] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().intermediateSumK<3>( tableau_.a[4] );

        dispatcher().calculateK<4>( Type::real( tableau_.c[3] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<4>( tableau_.b );
    } );
}

REGISTER_SOLVER( "RK4", RungeKutta4, false, "Runge-Kutta 4" );

} // namespace PHOENIX
