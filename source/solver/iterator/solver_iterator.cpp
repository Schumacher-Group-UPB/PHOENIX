/**
 * @file solver_iterator.cpp
 * @brief Per-step device upload of the time scalars and temporal envelope amplitudes.
 */

#include <omp.h>

#include <algorithm>
#include <cstring>

#include "core/types.hpp"
#include "system/system_parameters.hpp"
#include "solver/device_matrix.hpp"
#include "solver/solver.hpp"
#include "dsl/kernel_format.hpp"
#include "misc/commandline_io.hpp"

namespace {

/**
 * @brief Writes @p values to @p buffer unless the device already holds exactly these bits.
 * @param[in,out] buffer [PHOENIX::TaggedDeviceBuffer&] Destination, written from element 0.
 * @param[in,out] uploaded [std::vector<PHOENIX::Type::complex>&] Host copy of the device contents; updated after an upload.
 * @param[in] values [const std::vector<PHOENIX::Type::complex>&] The new contents.
 */
void uploadIfChanged( PHOENIX::TaggedDeviceBuffer& buffer, std::vector<PHOENIX::Type::complex>& uploaded,
                      const std::vector<PHOENIX::Type::complex>& values ) {
    if ( uploaded.size() == values.size() && std::memcmp( uploaded.data(), values.data(), values.size() * sizeof( PHOENIX::Type::complex ) ) == 0 )
        return;
    buffer.fromHostComplex( values.data(), values.size(), 0 );
    uploaded = values;
}

}

void PHOENIX::Solver::uploadTemporalSlices( TemporalAmplitude& ta, TemporalAmplitude::Slices& slices, std::size_t count, Type::real dt_slice ) {
    const std::size_t groups = ta.group_count;
    ta.stage.resize( count * groups );
    ta.stage_next.resize( count * groups );
    for ( std::size_t s = 0; s < count; ++s ) {
        const Type::real ts = system.p.t + Type::real( s ) * dt_slice;
        ta.envelope->updateTemporal( ts );
        std::copy( ta.envelope->temporal_envelope.begin(), ta.envelope->temporal_envelope.end(), ta.stage.begin() + std::ptrdiff_t( s * groups ) );
        ta.envelope->updateTemporal( ts + dt_slice );
        std::copy( ta.envelope->temporal_envelope.begin(), ta.envelope->temporal_envelope.end(), ta.stage_next.begin() + std::ptrdiff_t( s * groups ) );
    }
    uploadIfChanged( slices.amp, slices.amp_host, ta.stage );
    uploadIfChanged( slices.amp_next, slices.amp_next_host, ta.stage_next );
}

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
        uploadTemporalSlices( ta, base, size_t( K ), system.p.dt );
        for ( std::size_t l = 1; l < ta.levels.size(); ++l ) {
            auto& slices = ta.levels[l];
            const size_t substeps = size_t( 1 ) << ( 2 * l );
            const Type::real dt_level = system.p.dt / Type::real( substeps );
            slices.amp.ensure( *dispatcher_, osc_type, size_t( kMaxBatchSteps ) * substeps * groups, "osc" );
            slices.amp_next.ensure( *dispatcher_, osc_type, size_t( kMaxBatchSteps ) * substeps * groups, "osc" );
            uploadTemporalSlices( ta, slices, size_t( K ) * substeps, dt_level );
        }
    }
}