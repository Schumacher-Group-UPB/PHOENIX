/**
 * @file envelope_layers.cpp
 * @brief Minimal layer assignment of an envelope slot: `Envelope::finalizeLayers()`.
 * Pure-add terms with identical spatial parameters collapse into one term, layers sharing the same
 * temporal and move signature are summed into one buffer, and a slot containing any non-add
 * behaviour becomes one ordered operator chain evaluated into a single buffer, classified as
 * separable (`S(x) * T(t)`) or temporal.
 */

#include <algorithm>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "core/types.hpp"
#include "misc/print.hpp"
#include "system/envelope.hpp"

namespace {

using Env = PHOENIX::Envelope;

/**
 * @brief One output buffer of a finalized envelope: the terms and temporal components summed into it.
 */
struct Layer {
    std::vector<int> terms;      ///< Kept spatial term indices; their spatial profiles are combined.
    std::vector<int> temporals;  ///< Temporal component indices; their values are summed.
    std::vector<int> origin;     ///< Every original term that fed this layer, for logging.
    bool is_add = false;         ///< The layer holds pure-add terms and may be merged with others.
    int  order = 0;              ///< Smallest original term index, defines the layer order.
};

/**
 * @brief Groups the temporal components by the spatial term they are attached to.
 * An out-of-range attachment falls back to the last term.
 * @param[in] e [const Env&] Envelope whose temporal components are grouped.
 * @param[in] n_terms [int] Number of spatial terms of @p e; positive.
 * @return [std::vector<std::vector<int>>] For every term, the indices of its temporal components.
 */
std::vector<std::vector<int>> temporalsByTerm( const Env& e, int n_terms ) {
    std::vector<std::vector<int>> term_temporals( (size_t)n_terms );
    for ( int j = 0; j < (int)e.temporal.size(); j++ ) {
        int t = ( j < (int)e.temporal_term.size() ) ? e.temporal_term[(size_t)j] : 0;
        if ( t < 0 || t >= n_terms ) t = n_terms - 1;
        term_temporals[(size_t)t].push_back( j );
    }
    return term_temporals;
}

/**
 * @brief Text key identifying every parameter of spatial term @p i, used to find duplicates.
 * @param[in] e [const Env&] Envelope owning the term.
 * @param[in] i [int] Spatial term index.
 * @return [std::string] The key; equal keys mean identical spatial terms.
 */
std::string spatialSignature( const Env& e, int i ) {
    const int prec = std::numeric_limits<PHOENIX::Type::real>::max_digits10;
    std::ostringstream o;
    o << std::setprecision( prec ) << e.amp[i] << '|' << e.width_x[i] << '|' << e.width_y[i] << '|' << e.x[i] << '|' << e.y[i]
      << '|' << e.exponent[i] << '|' << e.k0_x[i] << '|' << e.k0_y[i] << '|' << e.m[i] << '|' << e.s_type[i] << '|'
      << e.s_behavior[i] << '|' << e.load_path[i] << '|' << e.expr[i] << '|' << (int)e.ads_mode[i] << '|' << e.ads_value[i]
      << '|' << (int)e.move_kind[i] << '|' << e.move_p1[i] << '|' << e.move_p2[i] << '|' << e.move_p3[i] << '|' << e.move_p4[i];
    if ( i < (int)e.move_points.size() ) {
        o << "|mp";
        for ( const auto v : e.move_points[i] ) o << ',' << v;
    }
    if ( i < (int)e.move_custom_path.size() ) o << "|mfp" << e.move_custom_path[i];
    return o.str();
}

/**
 * @brief Text key identifying every parameter of temporal component @p j.
 * @param[in] e [const Env&] Envelope owning the component.
 * @param[in] j [int] Temporal component index.
 * @return [std::string] The key; equal keys mean identical temporal components.
 */
std::string temporalSignature( const Env& e, int j ) {
    const int prec = std::numeric_limits<PHOENIX::Type::real>::max_digits10;
    std::ostringstream o;
    o << std::setprecision( prec ) << e.s_temp[j] << '|' << e.t0[j] << '|' << e.sigma[j] << '|' << e.freq[j] << '|'
      << e.load_path_temporal[j];
    return o.str();
}

/**
 * @brief Text key identifying the motion of spatial term @p i.
 * @param[in] e [const Env&] Envelope owning the term.
 * @param[in] i [int] Spatial term index.
 * @return [std::string] The key; equal keys mean identical motion.
 */
std::string moveSignature( const Env& e, int i ) {
    const int prec = std::numeric_limits<PHOENIX::Type::real>::max_digits10;
    std::ostringstream o;
    o << std::setprecision( prec ) << (int)e.move_kind[i] << ',' << e.move_p1[i] << ',' << e.move_p2[i] << ','
      << e.move_p3[i] << ',' << e.move_p4[i];
    if ( i < (int)e.move_points.size() ) {
        o << "|";
        for ( const auto pv : e.move_points[i] ) o << pv << ',';
    }
    return o.str();
}

/**
 * @brief Builds the initial layers: one per distinct pure-add spatial signature, one per other term.
 * Pure-add terms with an identical spatial signature share a layer and a representative term.
 * @param[in] e [const Env&] Envelope being finalized.
 * @param[in] term_temporals [const std::vector<std::vector<int>>&] Temporal components per term.
 * @param[in,out] rep [std::vector<int>&] Sized to the term count; receives each term's representative term.
 * @return [std::vector<Layer>] Pure-add layers in first-occurrence order followed by the non-add layers.
 */
std::vector<Layer> buildLayers( const Env& e, const std::vector<std::vector<int>>& term_temporals, std::vector<int>& rep ) {
    const int n_terms = (int)e.amp.size();
    std::vector<Layer> layers;
    std::unordered_map<std::string, int> sig_to_layer;
    for ( int i = 0; i < n_terms; i++ ) {
        rep[(size_t)i] = i;
        if ( e.behavior[i] != Env::Behavior::Add ) continue;
        const std::string sig = spatialSignature( e, i );
        auto it = sig_to_layer.find( sig );
        int li;
        if ( it == sig_to_layer.end() ) {
            Layer L;
            L.is_add = true;
            L.order = i;
            L.terms.push_back( i );
            li = (int)layers.size();
            sig_to_layer.emplace( sig, li );
            layers.push_back( std::move( L ) );
        } else {
            li = it->second;
            rep[(size_t)i] = layers[(size_t)li].terms.front();
        }
        auto& L = layers[(size_t)li];
        L.temporals.insert( L.temporals.end(), term_temporals[(size_t)i].begin(), term_temporals[(size_t)i].end() );
        L.origin.push_back( i );
    }

    for ( int i = 0; i < n_terms; i++ ) {
        if ( e.behavior[i] == Env::Behavior::Add ) continue;
        Layer L;
        L.is_add = false;
        L.order = i;
        L.terms.push_back( i );
        L.temporals = term_temporals[(size_t)i];
        L.origin.push_back( i );
        layers.push_back( std::move( L ) );
    }
    return layers;
}

/**
 * @brief Merges pure-add layers that share the same temporal components and motion.
 * The result is ordered by `Layer::order`.
 * @param[in] e [const Env&] Envelope being finalized.
 * @param[in] layers [std::vector<Layer>] Layers from buildLayers().
 * @param[in] label [const std::string&] Quoted slot name for log lines.
 * @param[in] log [bool] Emit a debug line for every merge.
 * @return [std::vector<Layer>] The merged layers.
 */
std::vector<Layer> mergeSharedTemporals( const Env& e, std::vector<Layer> layers, const std::string& label, bool log ) {
    std::vector<Layer> merged;
    std::unordered_map<std::string, int> key_to_layer;
    for ( auto& L : layers ) {
        if ( !L.is_add ) {
            merged.push_back( std::move( L ) );
            continue;
        }
        std::vector<std::string> keys;
        keys.reserve( L.temporals.size() );
        for ( int j : L.temporals ) keys.push_back( temporalSignature( e, j ) );
        std::sort( keys.begin(), keys.end() );
        std::string key;
        for ( const auto& k : keys ) {
            key += k;
            key.push_back( '\x1f' );
        }
        for ( int t : L.terms ) {
            key += moveSignature( e, t );
            key.push_back( '\x1f' );
        }
        auto it = key_to_layer.find( key );
        if ( it == key_to_layer.end() ) {
            key_to_layer.emplace( key, (int)merged.size() );
            merged.push_back( std::move( L ) );
        } else {
            Layer& M = merged[(size_t)it->second];
            if ( log ) {
                std::string temps;
                for ( int j : L.temporals ) temps += ( temps.empty() ? "" : "+" ) + e.s_temp[(size_t)j];
                PHOENIX::print::debug( "Envelope " + label + ": merging a layer sharing temporal ["
                                      + ( temps.empty() ? std::string( "none" ) : temps ) + "] (spatial profiles summed)" );
            }
            M.terms.insert( M.terms.end(), L.terms.begin(), L.terms.end() );
            M.origin.insert( M.origin.end(), L.origin.begin(), L.origin.end() );
            M.order = std::min( M.order, L.order );
        }
    }
    std::sort( merged.begin(), merged.end(), []( const Layer& a, const Layer& b ) { return a.order < b.order; } );
    return merged;
}

/**
 * @brief Collapses every term into one ordered layer, for a slot containing an operator chain.
 * @param[in] n_terms [int] Number of spatial terms.
 * @param[in] term_temporals [const std::vector<std::vector<int>>&] Temporal components per term.
 * @param[in,out] rep [std::vector<int>&] Reset so every term represents itself.
 * @return [Layer] The single layer holding all terms in declaration order.
 */
Layer collapseToChain( int n_terms, const std::vector<std::vector<int>>& term_temporals, std::vector<int>& rep ) {
    Layer all;
    all.is_add = false;
    all.order = 0;
    for ( int i = 0; i < n_terms; i++ ) {
        rep[(std::size_t)i] = i;
        all.terms.push_back( i );
        all.temporals.insert( all.temporals.end(), term_temporals[(std::size_t)i].begin(),
                              term_temporals[(std::size_t)i].end() );
        all.origin.push_back( i );
    }
    return all;
}

/**
 * @brief One temporal component inside a chain's symbolic factor: its signature and its index.
 */
using FactorSymbol = std::pair<std::string, int>;

/**
 * @brief Whether temporal component @p j is real-valued at every time.
 * Follows the kind precedence of Envelope::temporalComponentValue(): constant, loaded, iexp, cos,
 * gauss. A `time load` series may carry an imaginary part and an `iexp` with a non-zero frequency
 * oscillates in the complex plane; every other kind is real.
 * @param[in] e [const Env&] Envelope owning the component.
 * @param[in] j [int] Temporal component index.
 * @return [bool] true when the component's value is real for every t.
 */
bool realTemporal( const Env& e, int j ) {
    const Env::Temporal k = e.temporal[(size_t)j];
    if ( k & Env::Temporal::Constant ) return true;
    if ( k & Env::Temporal::Loaded ) return false;
    if ( k & Env::Temporal::IExp ) return e.freq[(size_t)j] == 0.0;
    return true;
}

/**
 * @brief Decides whether a finalized chain factors exactly into `S(x) * T(t)`.
 * Every term's temporal factor is the product of its non-constant components, kept as a sorted
 * multiset of component signatures. The accumulator's factor is propagated through the chain
 * exactly as Envelope::calculate() combines the values: the first term seeds it, `adaptive`
 * multiplies the term by the accumulator's factor, `replace` takes the term's factor, `multiply`
 * multiplies both, `divide` is only exact by a constant term (a time-dependent divisor also
 * changes the near-zero guard), and every other operator (`add`, `subtract`, `average`, `max`,
 * `min`) needs the accumulator and the term to carry the same factor, which is then preserved.
 * Only real-valued components are admitted, so the factor commutes with the `complex`,
 * `conjugate`, `real` and `imag` modifiers and with taking the real part of a real-valued slot.
 * Two components count as equal only when their signatures match, so equal functions spelt
 * differently are conservatively treated as different. Motion does not matter: the factorisation
 * holds pointwise.
 * @param[in] e [const Env&] Finalized chain; its terms are in chain order.
 * @param[out] factor [std::vector<int>&] Receives the temporal components whose product is `T(t)`.
 * @return [bool] true when the chain is separable.
 */
bool separableChainFactor( const Env& e, std::vector<int>& factor ) {
    factor.clear();
    const int n_terms = (int)e.amp.size();
    std::vector<std::vector<FactorSymbol>> term_factor( (size_t)n_terms );
    for ( int j = 0; j < (int)e.temporal.size(); j++ ) {
        if ( e.temporal[(size_t)j] & Env::Temporal::Constant ) continue;
        if ( !realTemporal( e, j ) ) return false;
        const int c = ( j < (int)e.temporal_term.size() ) ? e.temporal_term[(size_t)j] : 0;
        if ( c < 0 || c >= n_terms ) return false;
        term_factor[(size_t)c].emplace_back( temporalSignature( e, j ), j );
    }
    const auto product = []( std::vector<FactorSymbol> a, const std::vector<FactorSymbol>& b ) {
        a.insert( a.end(), b.begin(), b.end() );
        std::sort( a.begin(), a.end() );
        return a;
    };
    const auto same = []( const std::vector<FactorSymbol>& a, const std::vector<FactorSymbol>& b ) {
        if ( a.size() != b.size() ) return false;
        for ( std::size_t k = 0; k < a.size(); k++ )
            if ( a[k].first != b[k].first ) return false;
        return true;
    };

    std::vector<FactorSymbol> acc;
    for ( int c = 0; c < n_terms; c++ ) {
        std::vector<FactorSymbol> term = product( {}, term_factor[(size_t)c] );
        if ( c == 0 ) {
            acc = std::move( term );
            continue;
        }
        const Env::Behavior b = e.behavior[(size_t)c];
        if ( b & Env::Behavior::Adaptive ) term = product( term, acc );
        if ( b & Env::Behavior::Replace )
            acc = std::move( term );
        else if ( b & Env::Behavior::Divide ) {
            if ( !term.empty() ) return false;
        } else if ( b & Env::Behavior::Multiply )
            acc = product( acc, term );
        else if ( !same( acc, term ) )
            return false;
    }
    for ( const FactorSymbol& s : acc ) factor.push_back( s.second );
    return true;
}

/**
 * @brief Replaces @p v by the elements at the indices in @p kept, in that order.
 * @tparam V Vector type indexable by int.
 * @param[in,out] v [V&] Vector to permute and shrink.
 * @param[in] kept [const std::vector<int>&] Source indices of the elements to keep.
 */
template <class V> void keepIndices( V& v, const std::vector<int>& kept ) {
    V out;
    for ( int t : kept ) out.push_back( v[t] );
    v.swap( out );
}

/**
 * @brief Like keepIndices() for a vector that may be shorter than the term count.
 * Indices beyond the end of @p v contribute a default-constructed element.
 * @tparam V Vector type indexable by int.
 * @param[in,out] v [V&] Vector to permute and shrink.
 * @param[in] kept [const std::vector<int>&] Source indices of the elements to keep.
 */
template <class V> void keepIndicesOrDefault( V& v, const std::vector<int>& kept ) {
    V out;
    for ( int t : kept ) out.push_back( t < (int)v.size() ? v[t] : typename V::value_type{} );
    v.swap( out );
}

/**
 * @brief Reorders every per-term array of @p e to the layer order and records each term's layer.
 * Clears the loaded-matrix cache, whose entries are indexed by the old term order.
 * @param[in,out] e [Env&] Envelope whose per-term arrays are rewritten, including `group_identifier`.
 * @param[in] kept [const std::vector<int>&] Original term indices in layer order.
 * @param[in] term_layer [const std::vector<int>&] Layer of each original term; -1 for a dropped duplicate.
 */
void compactTerms( Env& e, const std::vector<int>& kept, const std::vector<int>& term_layer ) {
    std::vector<int> n_gid;
    for ( int t : kept ) n_gid.push_back( term_layer[(size_t)t] );
    keepIndices( e.amp, kept );
    keepIndices( e.width_x, kept );
    keepIndices( e.width_y, kept );
    keepIndices( e.x, kept );
    keepIndices( e.y, kept );
    keepIndices( e.exponent, kept );
    keepIndices( e.k0_x, kept );
    keepIndices( e.k0_y, kept );
    keepIndices( e.m, kept );
    keepIndices( e.s_type, kept );
    keepIndices( e.s_behavior, kept );
    keepIndices( e.load_path, kept );
    keepIndices( e.expr, kept );
    keepIndices( e.ads_mode, kept );
    keepIndices( e.ads_value, kept );
    keepIndices( e.move_kind, kept );
    keepIndices( e.move_p1, kept );
    keepIndices( e.move_p2, kept );
    keepIndices( e.move_p3, kept );
    keepIndices( e.move_p4, kept );
    keepIndicesOrDefault( e.move_points, kept );
    keepIndicesOrDefault( e.move_custom_path, kept );
    e.group_identifier.swap( n_gid );
    keepIndices( e.type, kept );
    keepIndices( e.behavior, kept );
    e.cache.clear();
}

/**
 * @brief Re-attaches the temporal components to the compacted term order and their layers.
 * @param[in,out] e [Env&] Envelope whose `temporal_term` and `temporal_layer` are rewritten.
 * @param[in] n_terms [int] Number of spatial terms before compaction.
 * @param[in] old_to_new [const std::vector<int>&] New index of each original term.
 * @param[in] term_layer [const std::vector<int>&] Layer of each original term.
 */
void remapTemporals( Env& e, int n_terms, const std::vector<int>& old_to_new, const std::vector<int>& term_layer ) {
    e.temporal_layer.assign( e.temporal.size(), 0 );
    for ( int j = 0; j < (int)e.temporal.size(); j++ ) {
        int t = ( j < (int)e.temporal_term.size() ) ? e.temporal_term[(size_t)j] : 0;
        if ( t < 0 || t >= n_terms ) t = n_terms - 1;
        const int new_term = old_to_new[(size_t)t];
        e.temporal_term[(size_t)j] = new_term;
        e.temporal_layer[(size_t)j] = term_layer[(size_t)new_term];
    }
}

/**
 * @brief Logs the layer assignment, one line per buffer.
 * @param[in] e [const Env&] Finalized envelope supplying the temporal names.
 * @param[in] layers [const std::vector<Layer>&] Final layers.
 * @param[in] n_terms [int] Number of spatial terms before collapsing.
 * @param[in] label [const std::string&] Quoted slot name for log lines.
 */
void logLayers( const Env& e, const std::vector<Layer>& layers, int n_terms, const std::string& label ) {
    const std::size_t n_before = (std::size_t)n_terms;
    PHOENIX::print::info( "Envelope " + label + ": " + std::to_string( n_before ) + " term(s) -> "
                          + std::to_string( layers.size() ) + " spatial buffer(s)" );
    for ( int g = 0; g < (int)layers.size(); g++ ) {
        const Layer& L = layers[(size_t)g];
        std::string temps;
        for ( int j : L.temporals ) temps += ( temps.empty() ? "" : "+" ) + e.s_temp[(size_t)j];
        std::string origins;
        for ( std::size_t k = 0; k < L.origin.size(); k++ )
            origins += ( k == 0 ? "" : "," ) + std::to_string( L.origin[k] );
        PHOENIX::print::info( "  buffer " + std::to_string( g ) + ": " + std::to_string( L.terms.size() )
                              + " spatial profile(s), " + std::to_string( L.temporals.size() ) + " temporal component(s) ["
                              + ( temps.empty() ? std::string( "none" ) : temps ) + "]" );
        if ( L.origin.size() > L.terms.size() || L.terms.size() > 1 )
            PHOENIX::print::info( "    <- terms {" + origins + "} collapsed into this buffer" );
    }
}

}

void PHOENIX::Envelope::finalizeLayers( const std::string& name, bool log ) {
    const int n_terms = (int)amp.size();
    const std::string label = name.empty() ? std::string( "<envelope>" ) : ( "'" + name + "'" );

    if ( n_terms == 0 ) {
        chain_ = false;
        separable_ = false;
        chain_factor_.clear();
        layer_count_ = 0;
        group_identifier.clear();
        temporal_layer.assign( temporal.size(), 0 );
        temporal_envelope.assign( 0, PHOENIX::Type::complex( 1.0, 0.0 ) );
        return;
    }

    const std::vector<std::vector<int>> term_temporals = temporalsByTerm( *this, n_terms );

    chain_ = false;
    for ( int i = 0; i < n_terms; i++ )
        if ( behavior[i] != Behavior::Add ) {
            chain_ = true;
            break;
        }

    std::vector<int> rep( (size_t)n_terms );
    std::vector<Layer> layers = buildLayers( *this, term_temporals, rep );
    layers = mergeSharedTemporals( *this, std::move( layers ), label, log );

    if ( chain_ ) {
        layers.clear();
        layers.push_back( collapseToChain( n_terms, term_temporals, rep ) );
        if ( log )
            PHOENIX::print::info( "Envelope " + label + ": operator chain, evaluated in order (one buffer)" );
    }

    std::vector<int> old_to_new( (size_t)n_terms, -1 );
    std::vector<int> term_layer( (size_t)n_terms, -1 );
    std::vector<int> kept;
    int next = 0;
    for ( int g = 0; g < (int)layers.size(); g++ )
        for ( int t : layers[(size_t)g].terms ) {
            old_to_new[(size_t)t] = next++;
            term_layer[(size_t)t] = g;
            kept.push_back( t );
        }
    for ( int i = 0; i < n_terms; i++ )
        if ( old_to_new[(size_t)i] < 0 ) old_to_new[(size_t)i] = old_to_new[(size_t)rep[(size_t)i]];

    compactTerms( *this, kept, term_layer );
    remapTemporals( *this, n_terms, old_to_new, term_layer );

    separable_ = chain_ && separableChainFactor( *this, chain_factor_ );
    if ( !separable_ ) chain_factor_.clear();
    if ( chain_ && log )
        PHOENIX::print::info( "Envelope " + label + ": the chain "
                              + ( separable_ ? std::string( "factors into a cached spatial buffer times one temporal factor" )
                                             : std::string( "has time dependence that does not factor out" ) ) );

    layer_count_ = (int)layers.size();
    temporal_envelope.assign( (std::size_t)layer_count_, PHOENIX::Type::complex( 1.0, 0.0 ) );

    if ( log ) logLayers( *this, layers, n_terms, label );

    normalizeComputeMode( name, log );
}
