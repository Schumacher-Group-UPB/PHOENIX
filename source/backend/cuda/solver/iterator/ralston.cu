#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/ralston.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

// MARK: Ralston

Ralston::Ralston( SystemParameters& system ) : Solver( system ) {
    k_max_ = 2;
    halo_size_ = 2;
    is_adaptive_ = false;
    name_ = "Ralston";
    description_ = "Ralston 2nd order method for time integration.";
    tableau_.order = 2;
    tableau_.c = { 0.0, 2.0 / 3.0 };
    tableau_.a = { {}, {}, { 2.0 / 3.0 } };
    tableau_.b = { 1.0 / 4.0, 3.0 / 4.0 };
    butcher_tableau_ = tableau_.format();
}

void Ralston::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1>( tableau_.a[2] );

        dispatcher().calculateK<2>( Type::real( tableau_.c[1] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<2>( tableau_.b );
    } );
}

REGISTER_SOLVER( "Ralston", Ralston, false, "Ralston 2nd order method for time integration." );

// MARK: Ralston3

Ralston3::Ralston3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    is_adaptive_ = false;
    name_ = "Ralston 3";
    description_ = "Ralston 3rd order method for time integration.";
    tableau_.order = 3;
    tableau_.c = { 0.0, 1.0 / 2.0, 3.0 / 4.0 };
    tableau_.a = { {}, {}, { 1.0 / 2.0 }, { 0.0, 3.0 / 4.0 } };
    tableau_.b = { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0 };
    butcher_tableau_ = tableau_.format();
}

void Ralston3::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1>( tableau_.a[2] );

        dispatcher().calculateK<2>( Type::real( tableau_.c[1] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().intermediateSumK<2>( tableau_.a[3] );

        dispatcher().calculateK<3>( Type::real( tableau_.c[2] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<3>( tableau_.b );
    } );
}

REGISTER_SOLVER( "Ralston3", Ralston3, false, "Ralston 3rd order method for time integration." );

// MARK: Ralston4

Ralston4::Ralston4( SystemParameters& system ) : Solver( system ) {
    // Four stages (calculateK<1..4>, four final weights), so k_max/halo must be 4.
    k_max_ = 4;
    halo_size_ = 4;
    is_adaptive_ = false;
    name_ = "Ralston 4";
    description_ = "Ralston 4th order method for time integration.";
    tableau_.order = 4;
    tableau_.c = { 0.0, 0.4, 0.51823725421, 0.51823725421 };
    tableau_.a = {
        {},
        {},
        { 0.4 },
        { 0.29697760924, 0.15875964497 },
        { 0.21810038822, -3.05096514869, 3.83286476047 },
    };
    tableau_.b = { 0.17476028226, -0.55148066287, 1.2055355994, 0.17118478122 };
    butcher_tableau_ = tableau_.format();
}

void Ralston4::step( bool variable_time_step ) {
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

REGISTER_SOLVER( "Ralston4", Ralston4, false, "Ralston 4th order method for time integration." );

} // namespace PHOENIX
