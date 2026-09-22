#include <omp.h>

// Include Cuda Kernel headers
#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "solver/solver.hpp"
#include "dsl/kernel_format.hpp"
#include "misc/commandline_io.hpp"

void PHOENIX::Solver::updateKernelTime() {
    // JIT param path: t/dt/t_max are named runtime params in DeviceArguments
    // (vector-loads, never baked), synced once per step. Created lazily on the
    // first sync; the concrete type follows the runtime precision ceiling so a
    // DSL kernel's `t : float64 | float32` resolution lands on the same vector.
    auto& params = dispatcher_->parameters();
    if ( !params.has( "t" ) ) {
        const auto time_type = system.precision == DSL::PrecisionCeiling::FP64
                                   ? DSL::VectorType::Float64
                                   : DSL::VectorType::Float32;
        params.createParameter( "t", time_type );
        params.createParameter( "dt", time_type );
        params.createParameter( "t_max", time_type );
    }
    params.setParameter( "t", system.p.t );
    params.setParameter( "dt", system.p.dt );
    params.setParameter( "t_max", system.t_max );
    params.syncToDevice();

    // Update the temporal envelope amplitudes at t and t+dt (the DSL kernels
    // read the amp / amp_next vectors via the JIT matrix bindings). The device
    // vectors follow the run's complex ceiling; the fp64 host values are
    // converted on upload.
    const DSL::VectorType osc_type = system.precision == DSL::PrecisionCeiling::FP64
                                         ? DSL::VectorType::Complex64
                                         : DSL::VectorType::Complex32;
    auto upload_osc = [&]( TaggedDeviceBuffer& dst, const Type::host_vector<Type::complex>& host ) {
        dst.ensure( *dispatcher_, osc_type, host.size(), "osc" );
        dst.fromHostComplex( host.data(), host.size() );
    };
    // C1 subplan 08: one amplitude vector per declared temporal slot (the fixed
    // pulse/pump/potential triple is gone). Each slot's Envelope is evaluated at
    // t and t+dt; the kernels interpolate with the stage abscissa w.
    for ( auto& ta : dev_temporal_amplitudes ) {
        if ( !ta.envelope || ta.envelope->temporal_envelope.empty() ) continue;
        ta.envelope->updateTemporal( system.p.t );
        upload_osc( ta.amp, ta.envelope->temporal_envelope );
    }
    for ( auto& ta : dev_temporal_amplitudes ) {
        if ( !ta.envelope || ta.envelope->temporal_envelope.empty() ) continue;
        ta.envelope->updateTemporal( system.p.t + system.p.dt );
        upload_osc( ta.amp_next, ta.envelope->temporal_envelope );
    }
}