/**
 * @file solver_cache.cpp
 * @brief Scalar time-series cache, display-mirror sync and history matrix writes.
 */

#include <vector>
#include <string>
#include <limits>

#include "core/types.hpp"
#include "solver/solver.hpp"

void PHOENIX::Solver::cacheValues() {
    cache_map_scalar["t"].emplace_back( system.p.t );
    const std::size_t ticks = cache_map_scalar["t"].size();

    auto push = [&]( const std::string& key, Type::real v ) {
        auto& col = cache_map_scalar[key];
        if ( col.size() + 1 < ticks )
            col.resize( ticks - 1, std::numeric_limits<Type::real>::quiet_NaN() );
        col.push_back( v );
    };

    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        const auto [lo, hi] = c.current->extrema();
        push( c.name + "_min", Math::abs( lo ) );
        push( c.name + "_max", Math::abs( hi ) );
    }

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
    if ( not system.scalarOutputSelected() )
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
    for ( const System::MatrixSlot& slot : matrix.registry().slots() ) {
        if ( !slot.active ) continue;
        MatrixContainer::SlotHandle h = matrix.handleFor( slot.name );
        if ( !h.bound ) continue;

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

        if ( h.complex_mat && h.complex_mat->persistentHost() )
            h.complex_mat->syncDisplayAggregate();
        else if ( h.real_mat && h.real_mat->persistentHost() )
            h.real_mat->syncDisplayAggregate();
    }
}

void PHOENIX::Solver::syncLevelDisplay( std::size_t serial ) {
    if ( !level_transfer_ ) return;
    level_display_serial_ = serial;
    level_display_.resize( refined_levels_.size() );
    for ( std::size_t i = 0; i < refined_levels_.size(); ++i ) {
        const SystemParameters::KernelParameters& lp = refined_levels_[i];
        for ( const MatrixContainer::StateComponent& c : refined_matrices_[i]->components() )
            level_display_[i][c.name] = c.current->extractRegion( 0, 0, lp.N_c, lp.N_r, 1, 1, 0 );
    }
}

const PHOENIX::Type::host_vector<PHOENIX::Type::complex>* PHOENIX::Solver::levelDisplayData( int level, const std::string& name, std::size_t serial ) const {
    if ( serial != level_display_serial_ || level < 1 || std::size_t( level ) > level_display_.size() ) return nullptr;
    const auto it = level_display_[std::size_t( level - 1 )].find( name );
    return it == level_display_[std::size_t( level - 1 )].end() ? nullptr : &it->second;
}

void PHOENIX::Solver::cacheMatrices() {
    if ( not system.historyOutputEnabled() )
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
