/**
 * @file launch_validation.cpp
 * @brief Pre-launch checks shared by `--validate` and the GUI Setup Validate button.
 */

#include "system/launch_validation.hpp"

#include "backend/backend.hpp"
#include "compute/device.hpp"
#include "solver/solver_factory.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {

LaunchChecks checkLaunch( const SystemParameters& sys ) {
    LaunchChecks out;
    const auto&  p = sys.p;

    if ( p.N_c == 0 || p.N_r == 0 )
        out.errors.push_back( "--N must be positive (got " + std::to_string( p.N_c ) + " " +
                              std::to_string( p.N_r ) + ")." );

    if ( p.subgrids_columns > 0 && p.N_c > 0 && p.N_c % p.subgrids_columns != 0 )
        out.errors.push_back( "--solver subgrid columns (" + std::to_string( p.subgrids_columns ) +
                              ") must divide N_c (" + std::to_string( p.N_c ) + ")." );
    if ( p.subgrids_rows > 0 && p.N_r > 0 && p.N_r % p.subgrids_rows != 0 )
        out.errors.push_back( "--solver subgrid rows (" + std::to_string( p.subgrids_rows ) +
                              ") must divide N_r (" + std::to_string( p.N_r ) + ")." );

    if ( !( sys.t_max > 0 ) && !sys.benchmark.kernels.enabled )
        out.errors.push_back( "--time END must be greater than 0." );
    if ( !( p.dt > 0 ) )
        out.errors.push_back( "--time step (\xCE\x94t) must be greater than 0." );
    if ( sys.output_schedule.global.enabled && !( sys.output_schedule.global.value > 0 ) )
        out.errors.push_back( "--process output cadence must be greater than 0." );
    for ( int c = 0; c < kOutputChannelCount; ++c ) {
        const auto ch = static_cast<OutputChannel>( c );
        if ( !sys.output_schedule.isOverridden( ch ) ) continue;
        const auto& cad = sys.output_schedule.effective( ch );
        if ( cad.enabled && !( cad.value > 0 ) )
            out.errors.push_back( std::string( "--process " ) + outputChannelName( ch ) +
                                  " every must be greater than 0." );
    }
    if ( sys.fft_cadence.enabled && !( sys.fft_cadence.value > 0 ) )
        out.errors.push_back( "--fft every must be greater than 0." );

    const auto solvers = SolverFactory::available_solvers();
    const auto scheme  = solvers.find( sys.iterator );
    if ( scheme == solvers.end() ) {
        std::string known;
        for ( const auto& s : solvers ) {
            if ( !known.empty() ) known += ", ";
            known += s.first;
        }
        out.errors.push_back( "Unknown --solver scheme '" + sys.iterator + "' (available: " + known + ")." );
    }

    const auto* backend = BackendRegistry::find( sys.backend );
    if ( !backend ) {
        out.errors.push_back( "Backend '" + sys.backend + "' is not compiled into this binary (available: " +
                              BackendRegistry::availableNames() + ")." );
    } else {
        if ( sys.precision == DSL::PrecisionCeiling::FP64 && !backend->supports_fp64 )
            out.errors.push_back( "Backend '" + sys.backend + "' cannot run at --precision fp64." );
        if ( sys.precision == DSL::PrecisionCeiling::FP32 && !backend->supports_fp32 )
            out.errors.push_back( "Backend '" + sys.backend + "' cannot run at --precision fp32." );

        const int n_devices = Compute::Device::count( sys.backend );
        if ( n_devices <= 0 )
            out.errors.push_back( "No " + sys.backend + " devices are visible." );
        else if ( sys.cuda_device < 0 || sys.cuda_device >= n_devices )
            out.errors.push_back( "--gpu " + std::to_string( sys.cuda_device ) + " is out of range (" +
                                  std::to_string( n_devices ) + " " + sys.backend + " device(s) visible)." );
    }

    if ( sys.use_adaptive_timestep && scheme != solvers.end() && !scheme->second.is_adaptive )
        out.warnings.push_back( "--solver adaptive is on but '" + sys.iterator +
                                "' uses a fixed timestep; \xCE\x94t will not adapt." );
    return out;
}

}
