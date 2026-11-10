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

extern const char* const kShapeNames[9];        ///< Name tables matching the index conventions of the edit structs.
extern const char* const kBehaviorNames[14];    ///< combine operators + common combinations
extern const char* const kTemporalNames[4];     ///< constant, gauss, iexp, cos
extern const char* const kMoveNames[5];         ///< none, linear, orbit, oscillate, rotate
extern const char* const kComputeModeNames[3];  ///< auto, cached, device

/**
 * @brief Parameter arity of a movement kind index (0=none .. 4=rotate).
 * @param[in] move_idx [int] TODO
 * @return [int] TODO
 */
int moveArity( int move_idx );

/**
 * @brief Composes the "+"-joined type string from a component's shape and flags.
 * @param[in] c [const SpatialComponentEdit&] TODO
 * @return [std::string] TODO
 */
std::string envTypeString( const SpatialComponentEdit& c );

/**
 * @brief Appends one spatial component, with its temporal list, to an Envelope.
 *
 * Shared by buildEnvelopeFromPanel and the matrix apply write-back so the mapping
 * cannot drift between the two paths. @p temporals may differ from
 * comp.temporals when the caller collapses all components into one fallback group.
 * Shared with the matrix write-back so the component-to-Envelope mapping cannot
 * drift between the editor and the apply path. An empty temporal list means a
 * constant layer; the layers themselves are summed on the host.
 * @param[in,out] env [Envelope&] TODO
 * @param[in] comp [const SpatialComponentEdit&] TODO
 * @param[in] temporals [const std::vector<TemporalComponentEdit>&] TODO
 */
void appendComponentToEnvelope( Envelope& env, const SpatialComponentEdit& comp,
                                const std::vector<TemporalComponentEdit>& temporals );

/**
 * @brief Builds an Envelope from all non-noise-layer spatial components.
 * Noise layers are excluded; they are applied separately on preview/apply.
 * Noise layers are excluded here because they are applied separately on preview
 * and apply. finalizeLayers() is called silently: preview rebuilds are frequent
 * and must not print. The cache vector is resized to the layer count first so
 * calculate() never indexes past its end.
 * @param[in] p [const EnvelopeEditorPanel&] TODO
 * @return [Envelope] TODO
 */
Envelope buildEnvelopeFromPanel( const EnvelopeEditorPanel& p );

/**
 * @brief Populates an editor panel's components from the descriptor's source_env.
 *
 * Called when a panel is first created and when the user switches target.
 * This is the reverse of the type and behaviour string tables: each stored type
 * bitmask is mapped back to the editor's shape index, behaviour index and
 * alternate-space index. A layer with no temporal entries still gets one in the
 * editor so the UI always has a row to show.
 * @param[in,out] p [EnvelopeEditorPanel&] TODO
 * @param[in] desc [const EnvelopeDescriptor&] TODO
 */
void populatePanelFromEnvelope( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc );

/**
 * @brief Downloads the selected target's current matrix data into
 * p.matrix_snapshot, so the preview shows the live state when no envelope
 * components are defined.
 * A complex or real device target is copied through getHostVector(), which
 * downloads it; a real target is widened to complex with a zero imaginary part
 * and flagged so the preview knows it is showing reals.
 * @param[in,out] p [EnvelopeEditorPanel&] TODO
 * @param[in] desc [const EnvelopeDescriptor&] TODO
 */
void loadMatrixSnapshot( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc );

/**
 * @brief Resolve the per-component noise seed for the next rebuild (0 = roll a new one).
 * An explicit seed wins and is remembered; otherwise the previous seed is reused
 * so the overlay does not change on every rebuild, and only the first rebuild
 * draws a fresh random seed.
 * @param[in,out] ns [NoiseState&] TODO
 */
void resolveNoiseSeed( NoiseState& ns );

template <typename T>
/**
 * @brief Applies one component's noise overlay to a W×H buffer, complex or real.
 *
 * Only noise-layer components reach here; regular layers never carry noise.
 * Noise comes from the shared Philox host RNG (Compute::Host::RNG), the same
 * generator the solver uses on the device. * @tparam T TODO

 * @param[in] ns [const NoiseState&] TODO
 * @param[in,out] buf [T*] TODO
 * @param[in] W [size_t] TODO
 * @param[in] H [size_t] TODO
 * @param[in] dx [Type::real] TODO
 * @param[in] dy [Type::real] TODO
 */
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

template <typename T>
/**
 * @brief Applies the noise-layer components of @p comps to a W×H buffer.
 *
 * A component is either a spatial envelope layer or a noise layer; only the noise
 * layers contribute. * @tparam T TODO

 * @param[in] comps [const std::vector<SpatialComponentEdit>&] TODO
 * @param[in,out] buf [T*] TODO
 * @param[in] W [size_t] TODO
 * @param[in] H [size_t] TODO
 * @param[in] dx [Type::real] TODO
 * @param[in] dy [Type::real] TODO
 */
inline void applyAllNoise( const std::vector<SpatialComponentEdit>& comps,
                           T* buf, size_t W, size_t H, Type::real dx, Type::real dy ) {
    for ( const auto& comp : comps ) {
        if ( !comp.enabled || !comp.is_noise_layer ) continue;
        applyComponentNoise( comp.noise, buf, W, H, dx, dy );
    }
}

/**
 * @brief Temporal type ↔ index helpers (0=constant, 1=gauss, 2=iexp, 3=cos).
 * @param[in] name [const std::string&] TODO
 * @return [int] TODO
 */
inline int temporalTypeFromString( const std::string& name ) {
    for ( int i = 0; i < 4; i++ )
        if ( name == kTemporalNames[i] ) return i;
    return 0;
}

/**
 * @brief Temporal index → type name (index clamped to the constant default).
 * @param[in] idx [int] TODO
 * @return [const char*] TODO
 */
inline const char* temporalTypeToString( int idx ) {
    return ( idx >= 0 && idx < 4 ) ? kTemporalNames[idx] : kTemporalNames[0];
}

}

#endif
