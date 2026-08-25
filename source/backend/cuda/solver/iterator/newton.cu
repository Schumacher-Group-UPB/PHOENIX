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
    butcher_tableau_ =
        "     0.0 | 0.0\n"
        "     -------------\n"
        "         | 1.0";
}
void Newton::step(bool variable_time_step) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( 0.0 ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().finalSumK<1, Type::real( 1.0 )>();
    } );

    return;
}

REGISTER_SOLVER( "Newton", Newton, false, "Newton" );

} // namespace PHOENIX
