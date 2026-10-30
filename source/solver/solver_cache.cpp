#include <vector>
#include <string>
#include <limits>

#include "core/types.hpp"
#include "solver/solver.hpp"

void PHOENIX::Solver::cacheValues() {
    cache_map_scalar["t"].emplace_back( system.p.t );
    const std::size_t ticks = cache_map_scalar["t"].size();

    // A column can first appear mid-run: a live guard flip allocates a state
    // component (e.g. the reservoir `n` when a pump arrives), so its extrema
    // column exists only from that tick on. Backfill the ticks it did not exist
    // for with NaN, so every series stays the same length and the table write
    // below can never index out of range.
    auto push = [&]( const std::string& key, Type::real v ) {
        auto& col = cache_map_scalar[key];
        if ( col.size() + 1 < ticks )
            col.resize( ticks - 1, std::numeric_limits<Type::real>::quiet_NaN() );
        col.push_back( v );
    };

    // Per-state-component extrema, one `<name>_min` / `<name>_max` column pair
    // for every active component (driven by the declared state list; no
    // hardcoded component names).
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        const auto [lo, hi] = c.current->extrema();
        push( c.name + "_min", Math::abs( lo ) );
        push( c.name + "_max", Math::abs( hi ) );
    }

    // Output every declared envelope's non-constant temporal buffers to
    // cache_map_scalar, one series per layer/buffer named
    // `<slot>_time_<g>_real` / `_imag`; the per-layer amp is the host sum of the
    // layer's temporal components.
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
            push( s.name + "_time_" + std::to_string( g ) + "_real", PHOENIX::Math::real( v ) );
            push( s.name + "_time_" + std::to_string( g ) + "_imag", PHOENIX::Math::imag( v ) );
        }
    }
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
    // Procedural display sync: walk the declared slots and pull down whichever
    // storage each resolves to. Host mirrors are kept only for matrices
    // allocated with display persistence (compute-only scratch has none), so
    // this never allocates a mirror it would then throw away.
    for ( const System::MatrixSlot& slot : matrix.registry().slots() ) {
        if ( !slot.active ) continue;
        MatrixContainer::SlotHandle h = matrix.handleFor( slot.name );
        if ( !h.bound ) continue;

        // FFT spectrum/mask: gather the full-grid tagged buffer into the
        // display mirror, then download that.
        if ( h.tagged ) {
            if ( h.complex_mat && h.complex_mat->persistentHost() ) {
                h.complex_mat->toSubgrids( h.tagged->devicePtr() );
                h.complex_mat->ensureHostCurrent();
            } else if ( h.real_mat && h.real_mat->persistentHost() ) {
                h.real_mat->toSubgrids( h.tagged->devicePtr() );
                h.real_mat->ensureHostCurrent();
            }
            continue;
        }

        // The envelope matrices hold one full grid per temporal group, so a
        // plain deviceToHostSync() would only refresh group 0; a multi-group
        // matrix is summed into the display mirror by syncDisplayAggregate().
        if ( h.complex_mat && h.complex_mat->persistentHost() )
            h.complex_mat->syncDisplayAggregate();
        else if ( h.real_mat && h.real_mat->persistentHost() )
            h.real_mat->syncDisplayAggregate();
    }
}

void PHOENIX::Solver::cacheMatrices() {
    // The write cadence is the `history` output channel, driven by the session;
    // this only applies the start/end time gate and writes.
    if ( not system.do_output_history_matrix )
        return;
    if ( system.p.t < system.output_history_start_time )
        return;
    if ( system.output_history_end_time > 0.0 && system.p.t > system.output_history_end_time )
        return;

    std::string suffix = "_" + std::to_string( system.p.t );
    if ( !system.output_plan.batch.empty() )
        system.filehandler.setMatricesBatch( system.output_plan.batch );
    outputMatrices( system.history_matrix_start_x, system.history_matrix_end_x, system.history_matrix_start_y, system.history_matrix_end_y, system.history_matrix_output_increment_x, system.history_matrix_output_increment_y, suffix, system.filehandler.matricesOutputPrefix( "history" ), &system.historyOutputKeys(), &system.output_plan.matrices );
}
