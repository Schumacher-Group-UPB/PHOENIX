#pragma once

#ifdef SFML_RENDER

#include <string>
#include "system/envelope.hpp"
#include "system/noise.hpp"
#include "source/gui/sfml/envelope/envelope_edit_state.hpp"
#include "source/gui/sfml/envelope/envelope_registry.hpp"

namespace PHOENIX::Gui {

// Conversion layer between the editor's UI state (SpatialComponentEdit etc.)
// and the solver's Envelope class.

// Name tables matching the index conventions of the edit structs.
extern const char* const kPolarizationNames[3]; // plus, minus, both
extern const char* const kBehaviorNames[5];     // add, multiply, replace, adaptive, complex
extern const char* const kTemporalNames[4];     // constant, gauss, iexp, cos

// "gauss+ring+..." string from the component's type flags.
std::string envTypeString( const SpatialComponentEdit& c );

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
// Shared by the CPU preview and the matrix apply path.
template <typename T>
inline void applyComponentNoise( const NoiseState& ns, T* buf, size_t W, size_t H,
                                 Type::real dx, Type::real dy ) {
    if ( !ns.enabled ) return;
    const uint32_t   s   = ns.last_used_seed;
    const Type::real amp = (Type::real)ns.amplitude;
    switch ( ns.type_idx ) {
        case 1:  Noise::addGaussianNoise( buf, W * H, amp, s ); break;
        case 2:  Noise::addCorrelatedNoise( buf, W, H, amp, s,
                     (Type::real)ns.correlation_length, dx, dy ); break;
        default: Noise::addUniformNoise( buf, W * H, amp, s ); break;
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
