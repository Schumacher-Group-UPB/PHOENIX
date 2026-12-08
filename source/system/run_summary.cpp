/**
 * @file run_summary.cpp
 * @brief End-of-run figures shared by the manifest and the GUI Run Summary window.
 */

#include "system/run_summary.hpp"

#include <algorithm>
#include <cmath>

#include "compute/device.hpp"
#include "dsl/kernel_format.hpp"
#include "misc/timeit.hpp"
#include "solver/device_matrix_base.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {

RunSummary captureRunSummary( const SystemParameters& system, bool failed, const std::string& error ) {
    RunSummary s;
    s.valid  = true;
    s.failed = failed;
    s.error  = error;

    const double tol = std::max( 1e-9, 1e-6 * std::fabs( (double)system.t_max ) );
    s.completed  = system.t_max > 0.0 && (double)system.p.t + tol >= (double)system.t_max;
    s.t_reached  = (double)system.p.t;
    s.t_max      = (double)system.t_max;
    s.dt         = (double)system.p.dt;
    s.iterations = (std::uint64_t)system.iteration;

    s.preparation_s = PHOENIX::TimeIt::preparationSeconds();
    s.wall_s        = PHOENIX::TimeIt::wallElapsed();
    s.steady_sim_s  = std::max( 0.0, (double)system.p.t - PHOENIX::TimeIt::wallStartSim() );
    const std::uint64_t steady_start = (std::uint64_t)PHOENIX::TimeIt::wallStartIter();
    s.steady_iters = s.iterations > steady_start ? s.iterations - steady_start : 0;

    s.N_c       = (int)system.p.N_c;
    s.N_r       = (int)system.p.N_r;
    s.subgrid_c = (int)system.p.subgrids_columns;
    s.subgrid_r = (int)system.p.subgrids_rows;
    s.L_x       = (double)system.p.L_x;
    s.L_y       = (double)system.p.L_y;
    s.device_mb = DeviceMatrixBase::global_total_device_mb_max;
    s.host_mb   = DeviceMatrixBase::global_total_host_mb_max;

    s.backend     = system.backend;
    s.precision   = DSL::precisionCeilingName( system.precision );
    s.rng_engine  = system.rng_engine;
    s.random_seed = std::to_string( (unsigned)system.random_seed );
    s.output_path = system.filehandler.outputPath;
    s.zone_summary = system.zoneSummary();

    const int device_idx = Compute::Device::selected( system.backend, system.cuda_device );
    s.device_name = device_idx >= 0 ? Compute::Device::info( system.backend, device_idx ).name : std::string( "n/a" );
    return s;
}

}
