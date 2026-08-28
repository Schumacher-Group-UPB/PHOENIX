#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/midpoint.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

MidPoint::MidPoint( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    is_adaptive_ = false;
    name_ = "MidPoint";
    description_ = "MidPoint integration";
    tableau_.order = 2;
    tableau_.c = { 0.0, 0.5 };
    tableau_.a = { {}, {}, { 0.5 } };
    tableau_.b = { 0.0, 1.0 };
    butcher_tableau_ = tableau_.format();
}

void MidPoint::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1>( tableau_.a[2] );

        dispatcher().calculateK<2>( Type::real( tableau_.c[1] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<2>( tableau_.b );
    } );
}

REGISTER_SOLVER( "MP", MidPoint, false, "MidPoint" );

} // namespace PHOENIX
