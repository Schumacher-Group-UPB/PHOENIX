#include <omp.h>

#include <algorithm>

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

    // Update the temporal envelope amplitudes (the DSL kernels read the amp /
    // amp_next vectors via the JIT matrix bindings). The device vectors follow
    // the run's complex ceiling; the fp64 host values are converted on upload.
    //
    // The buffers are batch-sliced: slice b holds the amplitudes at t + b*dt and
    // t + (b+1)*dt, matching the b-th step-block the plan recorded. Only the
    // first batch_steps_ slices are written; capacity is the full kMaxBatchSteps
    // so a changing batch length never reallocates (which would invalidate the
    // addresses the recorded plan bound).
    const DSL::VectorType osc_type = system.precision == DSL::PrecisionCeiling::FP64
                                         ? DSL::VectorType::Complex64
                                         : DSL::VectorType::Complex32;
    const int K = std::max( 1, batch_steps_ );
    for ( auto& ta : dev_temporal_amplitudes ) {
        if ( !ta.envelope || ta.envelope->temporal_envelope.empty() ) continue;
        ta.envelope->updateTemporal( system.p.t );
        const size_t groups = ta.envelope->temporal_envelope.size();
        if ( groups != ta.group_count ) {
            // A live envelope edit changed the group count; the bindings and the
            // emitted `n_<slot>` scalar change with it, so re-record the plan.
            ta.group_count = groups;
            parameters_are_dirty.store( true );
        }
        ta.amp.ensure( *dispatcher_, osc_type, size_t( kMaxBatchSteps ) * groups, "osc" );
        ta.amp_next.ensure( *dispatcher_, osc_type, size_t( kMaxBatchSteps ) * groups, "osc" );
        for ( int b = 0; b < K; ++b ) {
            const Type::real tb = system.p.t + Type::real( b ) * system.p.dt;
            const size_t off = size_t( b ) * groups;
            ta.envelope->updateTemporal( tb );
            ta.amp.fromHostComplex( ta.envelope->temporal_envelope.data(), groups, off );
            ta.envelope->updateTemporal( tb + system.p.dt );
            ta.amp_next.fromHostComplex( ta.envelope->temporal_envelope.data(), groups, off );
        }
    }
}