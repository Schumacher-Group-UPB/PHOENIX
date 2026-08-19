#include <omp.h>
#include "cuda/typedef.cuh"
#include "kernel/kernel_halo.cuh"
#include "system/system_parameters.hpp"
#include "cuda/cuda_matrix.cuh"
#include "backend/cuda/dispatcher_cuda.hpp"
#include "solver/iterator/ralston.cuh"
#include "solver/solver_factory.hpp"

namespace PHOENIX {

// MARK: Ralston
// ----------------------------------------------------------------------------------------------------- //
// ------------------------------------------- Ralston ------------------------------------------------- //
// ----------------------------------------------------------------------------------------------------- //

Ralston::Ralston( SystemParameters& system ) : Solver( system ) {
    k_max_ = 2;
    halo_size_ = 2;
    is_adaptive_ = false;
    name_ = "Ralston";
    description_ = "Ralston 2nd order method for time integration.";
    butcher_tableau_ =
        "     0.0     | 0.0     0.0    \n"
        "     2.0/3.0 | 2.0/3.0 0.0    \n"
        "     -------------------------\n"
        "             | 1.0/4.0 3.0/4.0";
}

void Ralston::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( 0.0 ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1, Type::real( 2.0 / 3.0 )>();

        dispatcher().calculateK<2>( Type::real( 2.0 / 3.0 ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<2, Type::real( 1.0 / 4.0 ), Type::real( 3.0 / 4.0 )>();
    } );
}

REGISTER_SOLVER( "Ralston", Ralston, false, "Ralston 2nd order method for time integration." );

// MARK: Ralston3
// ----------------------------------------------------------------------------------------------------- //
// ------------------------------------------- Ralston3 ------------------------------------------------ //
// ----------------------------------------------------------------------------------------------------- //

Ralston3::Ralston3( SystemParameters& system ) : Solver( system ) {
    k_max_ = 3;
    halo_size_ = 3;
    is_adaptive_ = false;
    name_ = "Ralston 3";
    description_ = "Ralston 3rd order method for time integration.";
    butcher_tableau_ =
        "     0.0     | 0.0     0.0     0.0    \n"
        "     1.0/2.0 | 1.0/2.0 0.0     0.0    \n"
        "     3.0/4.0 | 0.0     3.0/4.0 0.0    \n"
        "     ---------------------------------\n"
        "             | 2.0/9.0 1.0/3.0 4.0/9.0";
}

void Ralston3::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( 0.0 ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1, Type::real( 1.0 / 2.0 )>();

        dispatcher().calculateK<2>( Type::real( 1.0 / 2.0 ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().intermediateSumK<2, Type::real( 0.0 ), Type::real( 3.0 / 4.0 )>();

        dispatcher().calculateK<3>( Type::real( 3.0 / 4.0 ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<3, Type::real( 2.0 / 9.0 ), Type::real( 1.0 / 3.0 ), Type::real( 4.0 / 9.0 )>();
    } );
}

REGISTER_SOLVER( "Ralston3", Ralston3, false, "Ralston 3rd order method for time integration." );

// MARK: Ralston4
// ----------------------------------------------------------------------------------------------------- //
// ------------------------------------------- Ralston4 ------------------------------------------------ //
// ----------------------------------------------------------------------------------------------------- //

Ralston4::Ralston4( SystemParameters& system ) : Solver( system ) {
    // Four stages (calculateK<1..4>, four final weights), so k_max/halo must be 4.
    // They said 3, which made calculateK<4> write k_wavefunction slot 3 outside a
    // 3-deep allocation and underflowed `halo_size - Index` to 2^32-1 in the
    // stage-4 launch geometry. The name/description were RK3 copy-paste too.
    k_max_ = 4;
    halo_size_ = 4;
    is_adaptive_ = false;
    name_ = "Ralston 4";
    description_ = "Ralston 4th order method for time integration.";
    butcher_tableau_ =
        "     0.0           | 0.0            0.0           0.0           0.0          \n"
        "     0.4           | 0.4            0.0           0.0           0.0          \n"
        "     0.51823725421 | 0.29697760924  0.15875964497 0.0           0.0          \n"
        "     0.51823725421 | 0.21810038822 -3.05096514869 3.83286476047 0.0          \n"
        "     ------------------------------------------------------------------------\n"
        "                   | 0.17476028226 -0.55148066287 1.2055355994  0.17118478122";
}

void Ralston4::step( bool variable_time_step ) {
    dispatcher().solverSequence( true, [this] {
        dispatcher().calculateK<1>( Type::real( 0.0 ), KInput::Wavefunction, KInput::Reservoir );

        dispatcher().intermediateSumK<1, Type::real( 0.4 )>();

        dispatcher().calculateK<2>( Type::real( 0.4 ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().intermediateSumK<2, Type::real( 0.29697760924 ), Type::real( 0.15875964497 )>();

        dispatcher().calculateK<3>( Type::real( 0.51823725421 ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().intermediateSumK<3, Type::real( 0.21810038822 ), Type::real( -3.05096514869 ), Type::real( 3.83286476047 )>();

        dispatcher().calculateK<4>( Type::real( 0.51823725421 ), KInput::BufferWavefunction, KInput::BufferReservoir );

        dispatcher().finalSumK<4, Type::real( 0.17476028226 ), Type::real( -0.55148066287 ), Type::real( 1.2055355994 ), Type::real( 0.17118478122 )>();
    } );
}

REGISTER_SOLVER( "Ralston4", Ralston4, false, "Ralston 4th order method for time integration." );

} // namespace PHOENIX
