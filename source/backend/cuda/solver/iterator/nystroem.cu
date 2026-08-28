#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/cash_karp.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Nystroem::Nystroem( SystemParameters& system ) : Solver( system ) {
    k_max_ = 6;
    halo_size_ = 6;
    is_adaptive_ = false;
    name_ = "Nystroem";
    description_ = "Nystroem's fifth-order method";
    tableau_.order = 5;
    tableau_.c = { 0.0, 1.0 / 3.0, 2.0 / 5.0, 1.0, 2.0 / 3.0, 4.0 / 5.0 };
    tableau_.a = {
        {},
        {},
        { 1.0 / 3.0 },
        { 4.0 / 25.0, 6.0 / 25.0 },
        { 1.0 / 4.0, -3.0, 15.0 / 4.0 },
        { 2.0 / 27.0, 10.0 / 9.0, -50.0 / 81.0, 8.0 / 81.0 },
        { 2.0 / 25.0, 12.0 / 25.0, 2.0 / 15.0, 8.0 / 75.0 },
    };
    tableau_.b = { 23.0 / 192.0, 0.0, 125.0 / 192.0, 0.0, -27.0 / 64.0, 125.0 / 192.0 };
    butcher_tableau_ = tableau_.format();
}

void Nystroem::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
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

        dispatcher().finalSumK<6>( tableau_.b );
    } );
}

REGISTER_SOLVER( "Nystroem", Nystroem, false, "Nystroem's fifth-order method" );

} // namespace PHOENIX
