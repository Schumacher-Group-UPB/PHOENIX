#include <omp.h>

// Include Cuda Kernel headers
#include "cuda/typedef.cuh"
#include "system/system_parameters.hpp"
#include "cuda/cuda_matrix.cuh"
#include "solver/solver.hpp"
#include "dsl/kernel_format.hpp"
#include "misc/commandline_io.hpp"

void PHOENIX::Solver::updateKernelTime() {
    // JIT param path (D-35): t/dt/t_max are named runtime params in
    // DeviceArguments (vector-loads, never baked), synced once per step.
    // Created lazily on the first sync; the concrete type follows the build
    // precision so a DSL kernel's `t : float64 | float32` resolution (subplan
    // 15) lands on the same vector.
    auto& params = dispatcher_->parameters();
    if ( !params.has( "t" ) ) {
        const auto time_type = sizeof( Type::real ) == 8 ? DSL::VectorType::Float64 : DSL::VectorType::Float32;
        params.createParameter( "t", time_type );
        params.createParameter( "dt", time_type );
        params.createParameter( "t_max", time_type );
    }
    params.setParameter( "t", system.p.t );
    params.setParameter( "dt", system.p.dt );
    params.setParameter( "t_max", system.t_max );
    params.syncToDevice();

    // Update the temporal envelope amplitudes at t and t+dt (the DSL kernels
    // read the amp / amp_next vectors via the JIT matrix bindings).
    system.pulse.updateTemporal( system.p.t );
    system.potential.updateTemporal( system.p.t );
    system.pump.updateTemporal( system.p.t );
    dev_pulse_oscillation.amp = system.pulse.temporal_envelope;
    dev_potential_oscillation.amp = system.potential.temporal_envelope;
    dev_pump_oscillation.amp = system.pump.temporal_envelope;
    system.pulse.updateTemporal( system.p.t + system.p.dt );
    system.potential.updateTemporal( system.p.t + system.p.dt );
    system.pump.updateTemporal( system.p.t + system.p.dt );
    dev_pulse_oscillation.amp_next = system.pulse.temporal_envelope;
    dev_potential_oscillation.amp_next = system.potential.temporal_envelope;
    dev_pump_oscillation.amp_next = system.pump.temporal_envelope;
}