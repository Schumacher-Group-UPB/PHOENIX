#ifdef SFML_RENDER

#include "gui/envelope/envelope_model.hpp"

#include <random>

namespace PHOENIX::Gui {

const char* const kPolarizationNames[3] = { "plus", "minus", "both" };
const char* const kBehaviorNames[5]     = { "add", "multiply", "replace", "adaptive", "complex" };
const char* const kTemporalNames[4]     = { "constant", "gauss", "iexp", "cos" };

std::string envTypeString( const SpatialComponentEdit& c ) {
    std::string s;
    if ( c.flag_gauss )    s += ( s.empty() ? "" : "+" ) + std::string( "gauss" );
    if ( c.flag_ring )     s += ( s.empty() ? "" : "+" ) + std::string( "ring" );
    if ( c.flag_noDivide ) s += ( s.empty() ? "" : "+" ) + std::string( "noDivide" );
    if ( c.flag_outerExp ) s += ( s.empty() ? "" : "+" ) + std::string( "outerExponent" );
    if ( c.flag_local )    s += ( s.empty() ? "" : "+" ) + std::string( "local" );
    return s.empty() ? "gauss" : s;
}

void appendComponentToEnvelope( Envelope& env, const SpatialComponentEdit& comp,
                                const TemporalComponentEdit& temporal ) {
    env.addSpacial(
        comp.amp, comp.width_x, comp.width_y, comp.x, comp.y, comp.exponent,
        envTypeString( comp ),
        kPolarizationNames[comp.polarization_idx],
        kBehaviorNames[comp.behavior_idx],
        std::to_string( comp.m ),
        comp.k0_x, comp.k0_y,
        static_cast<Envelope::AdsMode>( comp.ads_idx ),
        (Type::real)comp.ads_value
    );
    // Each component carries its own temporal settings
    env.addTemporal( temporal.t0, temporal.sigma, temporal.freq,
                     kTemporalNames[temporal.type_idx] );
}

Envelope buildEnvelopeFromPanel( const EnvelopeEditorPanel& p ) {
    Envelope tmp;
    for ( const auto& comp : p.components ) {
        if ( comp.is_noise_layer || !comp.enabled ) continue; // noise layers and disabled handled separately
        appendComponentToEnvelope( tmp, comp, comp.temporal );
    }
    // Manually initialise cache vector with null pointers so calculate() doesn't go out-of-bounds
    tmp.cache.resize( tmp.amp.size() );
    return tmp;
}

void populatePanelFromEnvelope( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc ) {
    const Envelope* env = desc.source_env;
    p.components.clear();
    if ( !env || env->amp.empty() ) {
        p.selected_component = -1; // leave components empty; snapshot loaded by caller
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
        // Reverse-map EnvType bitmask to flag booleans
        c.flag_gauss    = ( env->type[i] & Envelope::EnvType::Gauss );
        c.flag_ring     = ( env->type[i] & Envelope::EnvType::Ring );
        c.flag_noDivide = ( env->type[i] & Envelope::EnvType::NoDivide );
        c.flag_outerExp = ( env->type[i] & Envelope::EnvType::OuterExponent );
        c.flag_local    = ( env->type[i] & Envelope::EnvType::Local );
        // Reverse-map Polarization enum to idx (0=plus, 1=minus, 2=both)
        if      ( env->pol[i] == Envelope::Polarization::Plus  ) c.polarization_idx = 0;
        else if ( env->pol[i] == Envelope::Polarization::Minus ) c.polarization_idx = 1;
        else                                                     c.polarization_idx = 2;
        // Reverse-map Behavior enum to idx (0=add, 1=multiply, 2=replace, 3=adaptive, 4=complex)
        if      ( env->behavior[i] == Envelope::Behavior::Multiply ) c.behavior_idx = 1;
        else if ( env->behavior[i] == Envelope::Behavior::Replace  ) c.behavior_idx = 2;
        else if ( env->behavior[i] == Envelope::Behavior::Adaptive ) c.behavior_idx = 3;
        else if ( env->behavior[i] == Envelope::Behavior::Complex  ) c.behavior_idx = 4;
        else                                                         c.behavior_idx = 0; // Add
        // Reverse-map AdsMode to GUI idx (0=none, 1=auto, 2=value)
        if ( i < (int)env->ads_mode.size() ) {
            switch ( env->ads_mode[i] ) {
                case Envelope::AdsMode::Auto:  c.ads_idx = 1; c.ads_value = 0.f; break;
                case Envelope::AdsMode::Value: c.ads_idx = 2; c.ads_value = (float)env->ads_value[i]; break;
                default:                       c.ads_idx = 0; c.ads_value = 0.f; break;
            }
        }
        // Temporal: each component maps to a temporal group via group_identifier
        if ( i < (int)env->group_identifier.size() ) {
            int g = env->group_identifier[i];
            if ( g >= 0 && g < env->groupSize() ) {
                c.temporal.t0    = (float)env->t0[g];
                c.temporal.sigma = (float)env->sigma[g];
                c.temporal.freq  = (float)env->freq[g];
                if      ( env->temporal[g] & Envelope::Temporal::Gauss ) c.temporal.type_idx = 1;
                else if ( env->temporal[g] & Envelope::Temporal::IExp  ) c.temporal.type_idx = 2;
                else if ( env->temporal[g] & Envelope::Temporal::Cos   ) c.temporal.type_idx = 3;
                else                                                     c.temporal.type_idx = 0;
            }
        }
        p.components.push_back( c );
    }
    p.selected_component = p.components.empty() ? -1 : 0;
    p.preview_dirty = true;
}

void loadMatrixSnapshot( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc ) {
    p.matrix_snapshot.clear();
    p.matrix_snapshot_is_real = false;
    if ( desc.host_target ) {
        p.matrix_snapshot.assign( desc.host_target->begin(), desc.host_target->end() );
    } else if ( desc.cmplx_target ) {
        const auto& hv = desc.cmplx_target->getHostVector(); // auto-downloads from device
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
    if ( !ns.enabled ) return;
    if ( ns.seed != 0 )
        ns.last_used_seed = (uint32_t)ns.seed;
    else if ( ns.last_used_seed == 0 )
        ns.last_used_seed = (uint32_t)std::random_device{}();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
