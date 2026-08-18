#pragma once

#ifdef SFML_RENDER

#include <string>
#include <vector>
#include "system/envelope.hpp"
#include "compute/host/rng.hpp"
#include "gui/envelope/envelope_edit_state.hpp"
#include "gui/envelope/envelope_registry.hpp"

namespace PHOENIX::Gui {

// Conversion layer between the editor's UI state (SpatialComponentEdit etc.)
// and the solver's Envelope class.

// Name tables matching the index conventions of the edit structs.
extern const char* const kPolarizationNames[3]; // plus, minus, both
extern const char* const kBehaviorNames[5];     // add, multiply, replace, adaptive, complex
extern const char* const kTemporalNames[4];     // constant, gauss, iexp, cos

// "gauss+ring+..." string from the component's type flags.
std::string envTypeString( const SpatialComponentEdit& c );

// Append one spatial component (with its temporal group) to an Envelope.
// Shared by buildEnvelopeFromPanel and the matrix apply write-back so the
// component→Envelope mapping can never drift between the two paths.
// `temporal` may differ from comp.temporal when the caller collapses all
// components into a single fallback group (see applyToMatrix).
void appendComponentToEnvelope( Envelope& env, const SpatialComponentEdit& comp,
                                const TemporalComponentEdit& temporal );

// Builds an Envelope from all non-noise-layer spatial components.
// Noise layers are excluded; they are applied separately on preview/apply.
Envelope buildEnvelopeFromPanel( const EnvelopeEditorPanel& p );

// Populate an editor panel's components from the descriptor's source_env.
// Called when a panel is first created and when the user switches target.
void populatePanelFromEnvelope( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc );

// Download the current matrix data for the selected target into
// p.matrix_snapshot, so the preview can show the current state when no
// envelope components are defined.
void loadMatrixSnapshot( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc );

// Resolve the per-component noise seed for the next rebuild (0 = roll a new one).
void resolveNoiseSeed( NoiseState& ns );

// Apply one component's noise overlay to a W×H buffer (complex or real).
// Shared by the CPU preview and the matrix apply path. Noise comes from the
// shared Philox host RNG (Compute::Host::RNG) — the same generator as the
// solver's device noise (subplan 06).
template <typename T>
inline void applyComponentNoise( const NoiseState& ns, T* buf, size_t W, size_t H,
                                 Type::real dx, Type::real dy ) {
    if ( !ns.enabled ) return;
    Compute::Host::RNG rng;
    const uint32_t   s   = ns.last_used_seed;
    const Type::real amp = (Type::real)ns.amplitude;
    switch ( ns.type_idx ) {
        case 1:  rng.fillGaussian( buf, W * H, amp, s ); break;
        case 2:  rng.fillCorrelated( buf, W, H, amp, s,
                     (Type::real)ns.correlation_length, dx, dy ); break;
        default: rng.fillUniform( buf, W * H, amp, s ); break;
    }
}

// Apply noise layers + per-component noise to a W×H buffer.
// Noise layers go first, then per-component noise.
template <typename T>
inline void applyAllNoise( const std::vector<SpatialComponentEdit>& comps,
                           T* buf, size_t W, size_t H, Type::real dx, Type::real dy ) {
    for ( const auto& comp : comps ) {
        if ( !comp.enabled ) continue;
        if ( comp.is_noise_layer )
            applyComponentNoise( comp.noise, buf, W, H, dx, dy );
    }
    for ( const auto& comp : comps ) {
        if ( !comp.enabled ) continue;
        if ( !comp.is_noise_layer )
            applyComponentNoise( comp.noise, buf, W, H, dx, dy );
    }
}

// Temporal type ↔ index helpers (0=constant, 1=gauss, 2=iexp, 3=cos).
inline int temporalTypeFromString( const std::string& name ) {
    for ( int i = 0; i < 4; i++ )
        if ( name == kTemporalNames[i] ) return i;
    return 0;
}

inline const char* temporalTypeToString( int idx ) {
    return ( idx >= 0 && idx < 4 ) ? kTemporalNames[idx] : kTemporalNames[0];
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
