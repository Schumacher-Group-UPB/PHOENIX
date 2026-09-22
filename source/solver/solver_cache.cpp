#include <vector>
#include <string>

#include "core/types.hpp"
#include "solver/solver.hpp"

void PHOENIX::Solver::cacheValues() {
    // System Time
    cache_map_scalar["t"].emplace_back( system.p.t );

    // Min and Max
    auto [min_plus, max_plus] = matrix.wavefunction_plus.extrema();
    cache_map_scalar["min_plus"].emplace_back( Math::abs( min_plus ) );
    cache_map_scalar["max_plus"].emplace_back( Math::abs( max_plus ) );

    // Output every declared envelope's non-constant temporal buffers to
    // cache_map_scalar (C1 subplan 20: one series per layer/buffer, named
    // `<slot>_time_<g>_real` / `_imag`; the per-layer amp is the host sum of the
    // layer's temporal components).
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() ) {
        if ( !s.envelope ) continue;
        const Envelope& env = *s.envelope;
        for ( int g = 0; g < env.groupSize(); g++ ) {
            bool constant_only = true;
            for ( int j = 0; j < (int)env.temporal.size(); j++ ) {
                if ( ( j < (int)env.temporal_layer.size() ? env.temporal_layer[(std::size_t)j] : 0 ) != g )
                    continue;
                if ( !( env.temporal[(std::size_t)j] & PHOENIX::Envelope::Temporal::Constant ) ) {
                    constant_only = false;
                    break;
                }
            }
            if ( constant_only )
                continue;
            const Type::complex v = ( g < (int)env.temporal_envelope.size() )
                                        ? env.temporal_envelope[(std::size_t)g]
                                        : Type::complex( 0.0, 0.0 );
            cache_map_scalar[s.name + "_time_" + std::to_string( g ) + "_real"].push_back( PHOENIX::Math::real( v ) );
            cache_map_scalar[s.name + "_time_" + std::to_string( g ) + "_imag"].push_back( PHOENIX::Math::imag( v ) );
        }
    }

    // TE/TM Guard
    if ( not system.use_twin_mode )
        return;

    // Same for _minus component if use_twin_mode is true
    const auto [min_minus, max_minus] = matrix.wavefunction_minus.extrema();
    cache_map_scalar["min_minus"].emplace_back( Math::abs( min_minus ) );
    cache_map_scalar["max_minus"].emplace_back( Math::abs( max_minus ) );
}

void PHOENIX::Solver::cacheToFiles() {
    if ( not system.doOutput( "all", "max", "scalar" ) )
        return;

    auto& file_max = filehandler.getFile( "scalar", "txt" );
    file_max << "index ";
    for ( const auto& [key, _] : cache_map_scalar ) file_max << key << " ";
    file_max << "\n";
    for ( int i = 0; i < cache_map_scalar["t"].size(); i++ ) {
        file_max << i << " ";
        for ( const auto& [_, vec] : cache_map_scalar ) file_max << vec[i] << " ";
        file_max << "\n";
    }
    file_max.close();
}

void PHOENIX::Solver::syncDisplayMatrices() {
    matrix.wavefunction_plus.deviceToHostSync();
    if ( system.use_twin_mode )
        matrix.wavefunction_minus.deviceToHostSync();
    if ( system.use_reservoir ) {
        matrix.reservoir_plus.deviceToHostSync();
        if ( system.use_twin_mode )
            matrix.reservoir_minus.deviceToHostSync();
    }
    // The envelope matrices hold one full grid per temporal group, so a plain
    // deviceToHostSync() would only refresh group 0 and the GUI would show a
    // single group of a multi-group pump/pulse/potential. syncDisplayAggregate()
    // pulls every group down and sums them into the display mirror.
    if ( system.use_pumps ) {
        matrix.pump_plus.syncDisplayAggregate();
        if ( system.use_twin_mode )
            matrix.pump_minus.syncDisplayAggregate();
    }
    if ( system.use_pulses ) {
        matrix.pulse_plus.syncDisplayAggregate();
        if ( system.use_twin_mode )
            matrix.pulse_minus.syncDisplayAggregate();
    }
    if ( system.use_potentials ) {
        matrix.potential_plus.syncDisplayAggregate();
        if ( system.use_twin_mode )
            matrix.potential_minus.syncDisplayAggregate();
    }
    matrix.rk_error.deviceToHostSync();
    if ( matrix.use_fft ) {
        matrix.fft_display_plus.toSubgrids( matrix.fft_plus.devicePtr() );
        matrix.fft_display_plus.deviceToHostSync();
        matrix.fft_mask_display_plus.toSubgrids( matrix.fft_mask_plus.devicePtr() );
        matrix.fft_mask_display_plus.deviceToHostSync();
        if ( matrix.use_twin_mode ) {
            matrix.fft_display_minus.toSubgrids( matrix.fft_minus.devicePtr() );
            matrix.fft_display_minus.deviceToHostSync();
            matrix.fft_mask_display_minus.toSubgrids( matrix.fft_mask_minus.devicePtr() );
            matrix.fft_mask_display_minus.deviceToHostSync();
        }
    }
}

// TODO: Support Multiple History Outputs, and also support piping them into a single file.
// something like "append" mode, that doesnt open a new file but instead appends to the existing one.
PHOENIX::Type::uint32 _local_history_output_counter = 1; // output_history_matrix_every
PHOENIX::Type::real  _local_history_last_t = 0.0;        // last history write time (ps-interval scheduling)
void PHOENIX::Solver::cacheMatrices() {
    if ( not system.do_output_history_matrix ) { // Don't output history matrix
        // Reset the scheduling state so a later re-enable starts clean.
        _local_history_output_counter = 1;
        _local_history_last_t = 0.0;
        return;
    }
    if ( system.p.t < system.output_history_start_time ) // Start time not reached
        return;
    if ( system.output_history_end_time > 0.0 && system.p.t > system.output_history_end_time ) // End time passed
        return;

    // ps-based interval takes precedence; otherwise fall back to the step counter.
    if ( system.history_interval_ps > 0.0 ) {
        if ( _local_history_last_t > 0.0 && system.p.t - _local_history_last_t < system.history_interval_ps )
            return;
        _local_history_last_t = system.p.t;
    } else {
        if ( _local_history_output_counter < system.output_history_matrix_every ) { // Not yet time to output
            _local_history_output_counter++;
            return;
        }
        _local_history_output_counter = 1;
    }
    std::string suffix = "_" + std::to_string( system.p.t );
    outputMatrices( system.history_matrix_start_x, system.history_matrix_end_x, system.history_matrix_start_y, system.history_matrix_end_y, system.history_matrix_output_increment, suffix, "timeoutput/" );
}
