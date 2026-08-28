#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/rule38.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Rule38::Rule38( SystemParameters& system ) : Solver( system ) {
    k_max_ = 4;
    halo_size_ = 4;
    is_adaptive_ = false;
    name_ = "Rule38";
    description_ = "Third-order Runge-Kutta method (3/8 rule)";
    tableau_.order = 3;
    tableau_.c = { 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0 };
    tableau_.a = { {}, {}, { 1.0 / 3.0 }, { -1.0 / 3.0, 1.0 }, { 1.0, -1.0, 1.0 } };
    tableau_.b = { 1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0 };
    butcher_tableau_ = tableau_.format();
}

void Rule38::step( bool variable_time_step ) {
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

REGISTER_SOLVER( "Rule38", Rule38, false, "Third-order Runge-Kutta method (3/8 rule)" );

} // namespace PHOENIX
