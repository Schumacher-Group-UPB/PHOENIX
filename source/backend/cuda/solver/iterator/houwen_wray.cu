#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/houwen_wray.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

HouwenWray::HouwenWray( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    is_adaptive_ = false;
    name_ = "HouwenWray";
    description_ = "Van der Houwen's/Wray's third-order method";
    tableau_.order = 3;
    tableau_.c = { 0.0, 8.0 / 15.0, 2.0 / 3.0 };
    tableau_.a = { {}, {}, { 8.0 / 15.0 }, { 1.0 / 4.0, 5.0 / 12.0 } };
    tableau_.b = { 1.0 / 4.0, 0.0, 3.0 / 4.0 };
    butcher_tableau_ = tableau_.format();
}

void HouwenWray::step(bool variable_time_step) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1>( tableau_.a[2] );

        dispatcher().calculateK<2>( Type::real( tableau_.c[1] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().intermediateSumK<2>( tableau_.a[3] );

        dispatcher().calculateK<3>( Type::real( tableau_.c[2] ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<3>( tableau_.b );
    } );
}

REGISTER_SOLVER( "HW", HouwenWray, false, "Houwen-Wray" );

} // namespace PHOENIX
