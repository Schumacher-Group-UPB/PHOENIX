#pragma once

#ifdef SFML_RENDER

/**
 * @file envelope_model.hpp
 * @brief Conversion layer between the editor's UI state and the solver's
 *        Envelope class.
 */

#include <string>
#include <vector>
#include "system/envelope.hpp"
#include "compute/host/rng.hpp"
#include "gui/envelope/envelope_edit_state.hpp"
#include "gui/envelope/envelope_registry.hpp"

namespace PHOENIX::Gui {

/** @brief Name tables matching the index conventions of the edit structs. */
extern const char* const kShapeNames[9];        ///< gauss, sech, lorentz, disk, parabola, sinc, exp, lattice, cross
extern const char* const kBehaviorNames[14];    ///< combine operators + common combinations
extern const char* const kTemporalNames[4];     ///< constant, gauss, iexp, cos
extern const char* const kMoveNames[5];         ///< none, linear, orbit, oscillate, rotate
extern const char* const kComputeModeNames[3];  ///< auto, cached, device

/** @brief Parameter arity of a movement kind index (0=none .. 4=rotate). */
int moveArity( int move_idx );

/** @brief "gauss+ring+..." string from the component's type flags. */
std::string envTypeString( const SpatialComponentEdit& c );

/**
 * @brief Append one spatial component (with its temporal component list) to an Envelope.
 * Shared by buildEnvelopeFromPanel and the matrix apply write-back so the
 * component→Envelope mapping can never drift between the two paths.
 * `temporals` may differ from comp.temporals when the caller collapses all
 * components into a single fallback group (see applyToMatrix).
 */
void appendComponentToEnvelope( Envelope& env, const SpatialComponentEdit& comp,
                                const std::vector<TemporalComponentEdit>& temporals );

/**
 * @brief Builds an Envelope from all non-noise-layer spatial components.
 * Noise layers are excluded; they are applied separately on preview/apply.
 */
Envelope buildEnvelopeFromPanel( const EnvelopeEditorPanel& p );

/**
 * @brief Populate an editor panel's components from the descriptor's source_env.
 * Called when a panel is first created and when the user switches target.
 */
void populatePanelFromEnvelope( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc );

/**
 * @brief Download the current matrix data for the selected target into
 * p.matrix_snapshot, so the preview can show the current state when no
 * envelope components are defined.
 */
void loadMatrixSnapshot( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc );

/** @brief Resolve the per-component noise seed for the next rebuild (0 = roll a new one). */
void resolveNoiseSeed( NoiseState& ns );

/**
 * @brief Apply one component's noise overlay to a W×H buffer (complex or real).
 * Shared by the CPU preview and the matrix apply path. Noise comes from the
 * shared Philox host RNG (Compute::Host::RNG) — the same generator as the
 * solver's device noise. Called only for noise-layer components (regular
 * layers never carry noise).
 */
template <typename T>
inline void applyComponentNoise( const NoiseState& ns, T* buf, size_t W, size_t H,
                                 Type::real dx, Type::real dy ) {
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

/**
 * @brief Apply noise-layer components to a W×H buffer.
 * A component is EITHER a spatial envelope layer OR a noise layer; only the
 * noise layers contribute noise (regular layers carry none).
 */
template <typename T>
inline void applyAllNoise( const std::vector<SpatialComponentEdit>& comps,
                           T* buf, size_t W, size_t H, Type::real dx, Type::real dy ) {
    for ( const auto& comp : comps ) {
        if ( !comp.enabled || !comp.is_noise_layer ) continue;
        applyComponentNoise( comp.noise, buf, W, H, dx, dy );
    }
}

/** @brief Temporal type ↔ index helpers (0=constant, 1=gauss, 2=iexp, 3=cos). */
inline int temporalTypeFromString( const std::string& name ) {
    for ( int i = 0; i < 4; i++ )
        if ( name == kTemporalNames[i] ) return i;
    return 0;
}

/** @brief Temporal index → type name (index clamped to the constant default). */
inline const char* temporalTypeToString( int idx ) {
    return ( idx >= 0 && idx < 4 ) ? kTemporalNames[idx] : kTemporalNames[0];
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
