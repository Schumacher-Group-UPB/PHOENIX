#include <omp.h>
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/iterator/newton.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

Newton::Newton( SystemParameters& system ) : Solver( system ) {
    k_max_ = 1;
    halo_size_ = 1;
    is_adaptive_ = false;
    name_ = "Newton";
    description_ = "Newton's method";
    tableau_.order = 1;
    tableau_.c = { 0.0 };
    tableau_.a = { {}, {} }; // a[1] = stage 1 (no sum)
    tableau_.b = { 1.0 };
    butcher_tableau_ = tableau_.format();
}
void Newton::step(bool variable_time_step) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( tableau_.c[0] ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().finalSumK<1>( tableau_.b );
    } );

    return;
}

REGISTER_SOLVER( "Newton", Newton, false, "Newton" );

} // namespace PHOENIX
