/**
 * @file envelope_model.cpp
 * @brief Conversion between the editor's component structs and a solver Envelope.
 */

#ifdef SFML_RENDER

#include "gui/envelope/envelope_model.hpp"

#include <algorithm>
#include <exception>
#include <random>

#include "system/filehandler.hpp"

namespace PHOENIX::Gui {

namespace {

template <typename Map>
/**
 * @brief First keyword of a parser table that maps to @p value.
 * A value may have aliases (`sub` / `subtract`, `lorentz` / `lorentzian`); the shortest key is returned, or the longest with @p longest.
 * @tparam Map Keyword table type, std::map<std::string, enum>.
 * @param[in] table [const Map&] Parser keyword table.
 * @param[in] value [typename Map::mapped_type] Enum value to find.
 * @param[in] longest [bool] Prefer the longest alias instead of the shortest.
 * @return [const char*] The keyword, with process lifetime (the table's key storage), or an empty string when absent.
 */
const char* keywordOf( const Map& table, typename Map::mapped_type value, bool longest = false ) {
    const std::string* best = nullptr;
    for ( const auto& entry : table ) {
        if ( entry.second != value ) continue;
        if ( !best || ( longest ? entry.first.size() > best->size() : entry.first.size() < best->size() ) ) best = &entry.first;
    }
    return best ? best->c_str() : "";
}

}

const std::vector<const char*>& shapeNames() {
    using E = Envelope::EnvType;
    static const std::vector<const char*> names = [] {
        std::vector<const char*> out;
        for ( E e : { E::Gauss, E::Sech, E::Lorentz, E::Disk, E::Parabola, E::Sinc, E::Exp, E::Lattice, E::Cross } )
            out.push_back( keywordOf( Envelope::TypeFromString, e ) );
        return out;
    }();
    return names;
}

const std::vector<const char*>& behaviorNames() {
    using B = Envelope::Behavior;
    static const std::vector<std::string> storage = [] {
        const auto kw = []( B b ) { return std::string( keywordOf( Envelope::BehaviorFromString, b, true ) ); };
        std::vector<std::string> out;
        for ( B b : { B::Add, B::Subtract, B::Multiply, B::Divide, B::Replace, B::Max, B::Min, B::Average } ) out.push_back( kw( b ) );
        out.push_back( kw( B::Add ) + "+" + kw( B::Complex ) );
        out.push_back( kw( B::Add ) + "+" + kw( B::Adaptive ) );
        out.push_back( kw( B::Multiply ) + "+" + kw( B::Complex ) );
        for ( B b : { B::Conjugate, B::Real, B::Imag } ) out.push_back( kw( b ) );
        return out;
    }();
    static const std::vector<const char*> names = [] {
        std::vector<const char*> out;
        for ( const std::string& s : storage ) out.push_back( s.c_str() );
        return out;
    }();
    return names;
}

const std::vector<const char*>& temporalNames() {
    using T = Envelope::Temporal;
    static const std::vector<const char*> names = [] {
        std::vector<const char*> out;
        for ( T t : { T::Constant, T::Gauss, T::IExp, T::Cos } ) out.push_back( keywordOf( Envelope::TemporalFromString, t ) );
        return out;
    }();
    return names;
}

const std::vector<const char*>& moveNames() {
    using M = Envelope::Move;
    static const std::vector<const char*> names = [] {
        std::vector<const char*> out;
        for ( M m : { M::None, M::Linear, M::Orbit, M::Oscillate, M::Rotate } ) out.push_back( keywordOf( Envelope::MoveFromString, m ) );
        return out;
    }();
    return names;
}

const std::vector<const char*>& computeModeNames() {
    using C = Envelope::ComputeMode;
    static const std::vector<const char*> names = [] {
        std::vector<const char*> out;
        for ( C c : { C::Auto, C::Cached, C::Device } ) out.push_back( keywordOf( Envelope::ComputeModeFromString, c ) );
        return out;
    }();
    return names;
}

int moveArity( int move_idx ) {
    switch ( move_idx ) {
        case 1: return 2;
        case 2: return 2;
        case 3: return 3;
        case 4: return 1;
        default: return 0;
    }
}

std::string envTypeString( const SpatialComponentEdit& c ) {
    std::string s = shapeNames()[(std::size_t)std::max( 0, std::min( 8, c.shape_idx ) )];
    if ( c.flag_ring )     s += ( s.empty() ? "" : "+" ) + std::string( "ring" );
    if ( c.flag_normalize ) s += ( s.empty() ? "" : "+" ) + std::string( "normalize" );
    if ( c.flag_outerExp ) s += ( s.empty() ? "" : "+" ) + std::string( "outerExponent" );
    if ( c.flag_local )    s += ( s.empty() ? "" : "+" ) + std::string( "local" );
    return s.empty() ? "gauss" : s;
}

void appendComponentToEnvelope( Envelope& env, const SpatialComponentEdit& comp,
                                const std::vector<TemporalComponentEdit>& temporals ) {
    const char* behaviour = behaviorNames()[(std::size_t)std::max( 0, std::min( 13, comp.behavior_idx ) )];
    const bool loaded = !comp.load_path.empty();
    if ( loaded ) {
        env.addSpacial( comp.load_path, comp.amp, behaviour );
    } else {
        env.addSpacial(
            comp.amp, comp.width_x, comp.width_y, comp.x, comp.y, comp.exponent,
            envTypeString( comp ),
            behaviour,
            std::to_string( comp.m ),
            comp.k0_x, comp.k0_y,
            static_cast<Envelope::AdsMode>( comp.ads_idx ),
            (Type::real)comp.ads_value
        );
    }
    if ( !loaded && comp.move_idx > 0 && comp.move_idx < 5 )
        env.addMove( static_cast<Envelope::Move>( comp.move_idx ),
                     comp.move_p1, comp.move_p2, comp.move_p3, comp.move_p4 );
    else if ( !loaded && comp.move_idx == 5 ) {
        std::vector<Type::real> pts( comp.move_points.begin(), comp.move_points.end() );
        env.addMove( Envelope::Move::Custom, 0, 0, 0, 0, std::move( pts ), comp.move_path );
    }
    if ( temporals.empty() ) {
        env.addTemporal( 0, 0, 0, "constant" );
    } else {
        for ( const TemporalComponentEdit& temporal : temporals ) {
            if ( !temporal.load_path.empty() )
                env.addTemporal( temporal.load_path );
            else
                env.addTemporal( temporal.t0, temporal.sigma, temporal.freq, temporalNames()[(std::size_t)temporal.type_idx] );
        }
    }
}

Envelope buildEnvelopeFromPanel( const EnvelopeEditorPanel& p ) {
    Envelope tmp;
    for ( const auto& comp : p.components ) {
        if ( comp.is_noise_layer || !comp.enabled ) continue;
        appendComponentToEnvelope( tmp, comp, comp.temporals );
    }
    tmp.compute_mode = static_cast<Envelope::ComputeMode>( std::max( 0, std::min( 2, p.compute_mode_idx ) ) );
    tmp.cache_after_steps = p.cache_after;
    tmp.finalizeLayers( std::string(), false );
    tmp.cache.resize( tmp.amp.size() );
    return tmp;
}

void populatePanelFromEnvelope( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc ) {
    const Envelope* env = desc.source_env;
    p.components.clear();
    if ( env ) {
        p.compute_mode_idx = static_cast<int>( env->compute_mode );
        p.cache_after      = env->cache_after_steps;
    }
    if ( !env || env->amp.empty() ) {
        p.selected_component = -1;
        p.preview_dirty = true;
        return;
    }
    for ( int i = 0; i < (int)env->amp.size(); i++ ) {
        SpatialComponentEdit c;
        c.amp      = (float)env->amp[i];
        c.width_x  = (float)env->width_x[i];
        c.width_y  = (float)env->width_y[i];
        c.x        = (float)env->x[i];
        c.y        = (float)env->y[i];
        c.exponent = (float)env->exponent[i];
        c.k0_x     = (float)env->k0_x[i];
        c.k0_y     = (float)env->k0_y[i];
        c.m        = env->m[i];
        if ( i < (int)env->load_path.size() ) c.load_path = env->load_path[(std::size_t)i];
        c.flag_ring     = ( env->type[i] & Envelope::EnvType::Ring );
        c.flag_normalize = ( env->type[i] & Envelope::EnvType::Normalize );
        c.flag_outerExp = ( env->type[i] & Envelope::EnvType::OuterExponent );
        c.flag_local    = ( env->type[i] & Envelope::EnvType::Local );
        if      ( env->type[i] & Envelope::EnvType::Sech )     c.shape_idx = 1;
        else if ( env->type[i] & Envelope::EnvType::Lorentz )  c.shape_idx = 2;
        else if ( env->type[i] & Envelope::EnvType::Disk )     c.shape_idx = 3;
        else if ( env->type[i] & Envelope::EnvType::Parabola ) c.shape_idx = 4;
        else if ( env->type[i] & Envelope::EnvType::Sinc )     c.shape_idx = 5;
        else if ( env->type[i] & Envelope::EnvType::Exp )      c.shape_idx = 6;
        else if ( env->type[i] & Envelope::EnvType::Lattice )  c.shape_idx = 7;
        else if ( env->type[i] & Envelope::EnvType::Cross )    c.shape_idx = 8;
        else                                                   c.shape_idx = 0;
        const auto b = env->behavior[i];
        if ( b & Envelope::Behavior::Conjugate ) c.behavior_idx = 11;
        else if ( b & Envelope::Behavior::Real ) c.behavior_idx = 12;
        else if ( b & Envelope::Behavior::Imag ) c.behavior_idx = 13;
        else if ( ( b & Envelope::Behavior::Add ) && ( b & Envelope::Behavior::Complex ) ) c.behavior_idx = 8;
        else if ( ( b & Envelope::Behavior::Multiply ) && ( b & Envelope::Behavior::Complex ) ) c.behavior_idx = 10;
        else if ( ( b & Envelope::Behavior::Add ) && ( b & Envelope::Behavior::Adaptive ) ) c.behavior_idx = 9;
        else if ( b & Envelope::Behavior::Subtract ) c.behavior_idx = 1;
        else if ( b & Envelope::Behavior::Multiply ) c.behavior_idx = 2;
        else if ( b & Envelope::Behavior::Divide )   c.behavior_idx = 3;
        else if ( b & Envelope::Behavior::Replace )  c.behavior_idx = 4;
        else if ( b & Envelope::Behavior::Max )      c.behavior_idx = 5;
        else if ( b & Envelope::Behavior::Min )      c.behavior_idx = 6;
        else if ( b & Envelope::Behavior::Average )  c.behavior_idx = 7;
        else                                         c.behavior_idx = 0;
        if ( i < (int)env->ads_mode.size() ) {
            switch ( env->ads_mode[i] ) {
                case Envelope::AdsMode::Auto:  c.ads_idx = 1; c.ads_value = 0.f; break;
                case Envelope::AdsMode::Value: c.ads_idx = 2; c.ads_value = (float)env->ads_value[i]; break;
                default:                       c.ads_idx = 0; c.ads_value = 0.f; break;
            }
        }
        if ( i < (int)env->move_kind.size() ) {
            c.move_idx = (int)env->move_kind[i];
            c.move_p1 = i < (int)env->move_p1.size() ? (float)env->move_p1[i] : 0.f;
            c.move_p2 = i < (int)env->move_p2.size() ? (float)env->move_p2[i] : 0.f;
            c.move_p3 = i < (int)env->move_p3.size() ? (float)env->move_p3[i] : 0.f;
            c.move_p4 = i < (int)env->move_p4.size() ? (float)env->move_p4[i] : 0.f;
            if ( i < (int)env->move_points.size() ) {
                c.move_points.clear();
                for ( const auto v : env->move_points[i] ) c.move_points.push_back( (float)v );
            }
            if ( i < (int)env->move_custom_path.size() ) c.move_path = env->move_custom_path[i];
        }
        for ( int j = 0; j < (int)env->temporal.size(); j++ ) {
            if ( ( j < (int)env->temporal_term.size() ? env->temporal_term[(std::size_t)j] : 0 ) != i )
                continue;
            TemporalComponentEdit t;
            t.t0    = (float)env->t0[(std::size_t)j];
            t.sigma = (float)env->sigma[(std::size_t)j];
            t.freq  = (float)env->freq[(std::size_t)j];
            if ( (std::size_t)j < env->load_path_temporal.size() ) t.load_path = env->load_path_temporal[(std::size_t)j];
            if      ( env->temporal[(std::size_t)j] & Envelope::Temporal::Gauss ) t.type_idx = 1;
            else if ( env->temporal[(std::size_t)j] & Envelope::Temporal::IExp  ) t.type_idx = 2;
            else if ( env->temporal[(std::size_t)j] & Envelope::Temporal::Cos   ) t.type_idx = 3;
            else                                                                   t.type_idx = 0;
            c.temporals.push_back( t );
        }
        if ( c.temporals.empty() ) c.temporals.push_back( TemporalComponentEdit{} );
        p.components.push_back( c );
    }
    p.selected_component = p.components.empty() ? -1 : 0;
    p.preview_dirty = true;
}

bool loadEnvelopeFiles( Envelope& env, FileHandler& filehandler, const Envelope::Dimensions& dim, std::string& error ) {
    const auto named = []( const std::vector<std::string>& paths ) {
        return std::any_of( paths.begin(), paths.end(), []( const std::string& s ) { return !s.empty(); } );
    };
    if ( !named( env.load_path ) && !named( env.load_path_temporal ) ) return true;
    try {
        env.prepareCache( filehandler, dim );
    } catch ( const std::exception& e ) {
        error = e.what();
        return false;
    }
    return true;
}

void loadMatrixSnapshot( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc ) {
    p.matrix_snapshot.clear();
    p.matrix_snapshot_is_real = false;
    if ( desc.host_target ) {
        p.matrix_snapshot.assign( desc.host_target->begin(), desc.host_target->end() );
    } else if ( desc.cmplx_target ) {
        const auto& hv = desc.cmplx_target->getHostVector();
        p.matrix_snapshot.assign( hv.begin(), hv.end() );
    } else if ( desc.real_target ) {
        const auto& hv = desc.real_target->getHostVector();
        p.matrix_snapshot.resize( hv.size() );
        for ( size_t i = 0; i < hv.size(); ++i )
            p.matrix_snapshot[i] = Type::complex{ hv[i], 0 };
        p.matrix_snapshot_is_real = true;
    }
}

void resolveNoiseSeed( NoiseState& ns ) {
    if ( ns.seed != 0 )
        ns.last_used_seed = (uint32_t)ns.seed;
    else if ( ns.last_used_seed == 0 )
        ns.last_used_seed = (uint32_t)std::random_device{}();
}

}

#endif
