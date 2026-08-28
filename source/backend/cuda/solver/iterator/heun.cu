#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/heun.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

// MARK: Heun2

Heun2::Heun2( SystemParameters& system ) : Solver( system ) {
    k_max_ = 2;
    halo_size_ = 2;
    is_adaptive_ = false;
    name_ = "Heun2";
    description_ = "Heun's";
    tableau_.order = 2;
    tableau_.c = { 0.0, 1.0 };
    tableau_.a = { {}, {}, { 1.0 } };
    tableau_.b = { 0.5, 0.5 };
    butcher_tableau_ = tableau_.format();
}

void Heun2::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1>( tableau_.a[2] );

        dispatcher().calculateK<2>( Type::real( tableau_.c[1] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<2>( tableau_.b );
    } );
}

REGISTER_SOLVER( "Heun2", Heun2, false, "Heun2" );

// MARK: Heun3

Heun3::Heun3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    is_adaptive_ = false;
    name_ = "Heun3";
    description_ = "Heun's third-order method";
    tableau_.order = 3;
    tableau_.c = { 0.0, 1.0 / 3.0, 2.0 / 3.0 };
    tableau_.a = { {}, {}, { 1.0 / 3.0 }, { 0.0, 2.0 / 3.0 } };
    tableau_.b = { 1.0 / 4.0, 0.0, 3.0 / 4.0 };
    butcher_tableau_ = tableau_.format();
}

void Heun3::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1>( tableau_.a[2] );

        dispatcher().calculateK<2>( Type::real( tableau_.c[1] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().intermediateSumK<2>( tableau_.a[3] );

        dispatcher().calculateK<3>( Type::real( tableau_.c[2] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<3>( tableau_.b );
    } );
}

REGISTER_SOLVER( "Heun3", Heun3, false, "Heun3" );

} // namespace PHOENIX
