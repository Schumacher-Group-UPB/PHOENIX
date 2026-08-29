#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/ssprk3.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

SSPRK3::SSPRK3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    is_adaptive_ = false;
    name_ = "SSPRK3";
    description_ = "Strong Stability Preserving Runge Kutta 3";
    tableau_.order = 3;
    tableau_.c = { 0.0, 1.0, 1.0 };
    tableau_.a = { {}, {}, { 1.0 }, { 1.0 / 4.0, 1.0 / 4.0 } };
    tableau_.b = { 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0 };
    butcher_tableau_ = tableau_.format();
}

void SSPRK3::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1>( tableau_.a[2] );

        dispatcher().calculateK<2>( Type::real( tableau_.c[1] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().intermediateSumK<2>( tableau_.a[3] );

        dispatcher().calculateK<3>( Type::real( tableau_.c[2] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<3>( tableau_.b );
    } );
}

REGISTER_SOLVER( "SSPRK3", SSPRK3, false, "Strong Stability Preserving Runge Kutta 3" );

} // namespace PHOENIX
