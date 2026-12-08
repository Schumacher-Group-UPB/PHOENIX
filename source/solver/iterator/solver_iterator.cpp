/**
 * @file solver_iterator.cpp
 * @brief Per-step device upload of the time scalars and temporal envelope amplitudes.
 */

#include <omp.h>

#include <algorithm>

#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "solver/solver.hpp"
#include "dsl/kernel_format.hpp"
#include "misc/commandline_io.hpp"

void PHOENIX::Solver::updateKernelTime() {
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

    const DSL::VectorType osc_type = system.precision == DSL::PrecisionCeiling::FP64
                                         ? DSL::VectorType::Complex64
                                         : DSL::VectorType::Complex32;
    const int K = std::max( 1, batch_steps_ );
    for ( auto& ta : dev_temporal_amplitudes ) {
        if ( !ta.envelope || ta.envelope->temporal_envelope.empty() ) continue;
        ta.envelope->updateTemporal( system.p.t );
        const size_t groups = ta.envelope->temporal_envelope.size();
        if ( groups != ta.group_count ) {
            ta.group_count = groups;
            parameters_are_dirty.store( true );
        }
        auto& base = ta.levels.front();
        base.amp.ensure( *dispatcher_, osc_type, size_t( kMaxBatchSteps ) * groups, "osc" );
        base.amp_next.ensure( *dispatcher_, osc_type, size_t( kMaxBatchSteps ) * groups, "osc" );
        for ( int b = 0; b < K; ++b ) {
            const Type::real tb = system.p.t + Type::real( b ) * system.p.dt;
            const size_t off = size_t( b ) * groups;
            ta.envelope->updateTemporal( tb );
            base.amp.fromHostComplex( ta.envelope->temporal_envelope.data(), groups, off );
            ta.envelope->updateTemporal( tb + system.p.dt );
            base.amp_next.fromHostComplex( ta.envelope->temporal_envelope.data(), groups, off );
        }
        for ( std::size_t l = 1; l < ta.levels.size(); ++l ) {
            auto& slices = ta.levels[l];
            const size_t substeps = size_t( 1 ) << ( 2 * l );
            const Type::real dt_level = system.p.dt / Type::real( substeps );
            slices.amp.ensure( *dispatcher_, osc_type, substeps * groups, "osc" );
            slices.amp_next.ensure( *dispatcher_, osc_type, substeps * groups, "osc" );
            for ( size_t s = 0; s < substeps; ++s ) {
                const Type::real ts = system.p.t + Type::real( s ) * dt_level;
                ta.envelope->updateTemporal( ts );
                slices.amp.fromHostComplex( ta.envelope->temporal_envelope.data(), groups, s * groups );
                ta.envelope->updateTemporal( ts + dt_level );
                slices.amp_next.fromHostComplex( ta.envelope->temporal_envelope.data(), groups, s * groups );
            }
        }
    }
}