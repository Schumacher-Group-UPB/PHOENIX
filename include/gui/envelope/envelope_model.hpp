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
#include "system/filehandler.hpp"
#include "compute/host/rng.hpp"
#include "gui/envelope/envelope_edit_state.hpp"
#include "gui/envelope/envelope_registry.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Spatial shape names of the editor's shape combo, in Envelope::EnvType value order.
 * Read from the parser's keyword table, so the editor offers exactly the shapes `type <t>` accepts.
 * @return [const std::vector<const char*>&] `gauss, sech, lorentz, disk, parabola, sinc, exp, lattice, cross`; the storage lives for the process.
 */
const std::vector<const char*>& shapeNames();
/**
 * @brief Combine behaviours of the editor's behaviour combo: the operators, then the combinations the CLI spells as separate flags, then the unary modifiers.
 * Every token comes from `Envelope::BehaviorFromString`.
 * @return [const std::vector<const char*>&] Entries such as `add`, `add+complex`, `conjugate`.
 */
const std::vector<const char*>& behaviorNames();
/**
 * @brief Temporal type names in the editor's index order (constant, gauss, iexp, cos), read from `Envelope::TemporalFromString`.
 * @return [const std::vector<const char*>&] The four names.
 */
const std::vector<const char*>& temporalNames();
/**
 * @brief Movement kinds the editor offers (none, linear, orbit, oscillate, rotate), read from `Envelope::MoveFromString`; `custom` has its own editor.
 * @return [const std::vector<const char*>&] The five names in Envelope::Move value order.
 */
const std::vector<const char*>& moveNames();
/**
 * @brief Compute-mode names (auto, cached, device) read from `Envelope::ComputeModeFromString`.
 * @return [const std::vector<const char*>&] The three names in Envelope::ComputeMode value order.
 */
const std::vector<const char*>& computeModeNames();

/**
 * @brief Parameter arity of a movement kind index (0=none .. 4=rotate).
 * @param[in] move_idx [int] Movement kind index, 0 (none) to 4 (rotate).
 * @return [int] Number of movement parameters the kind takes.
 */
int moveArity( int move_idx );

/**
 * @brief Composes the "+"-joined type string from a component's shape and flags.
 * @param[in] c [const SpatialComponentEdit&] Component whose shape index and modifier flags are combined.
 * @return [std::string] Type string such as "gauss+ring".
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
 * constant layer; the layers themselves are summed on the host. A component with a
 * `load_path` is appended as a file-backed term (shape and movement are not carried), and
 * a temporal component with a `load_path` as a `time load` term.
 * @param[in,out] env [Envelope&] Envelope that receives the component.
 * @param[in] comp [const SpatialComponentEdit&] Spatial component to append.
 * @param[in] temporals [const std::vector<TemporalComponentEdit>&] Temporal components attached to @p comp.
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
 * @param[in] p [const EnvelopeEditorPanel&] Panel whose non-noise spatial components and temporals are used.
 * @return [Envelope] The assembled envelope.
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
 * @param[in,out] p [EnvelopeEditorPanel&] Panel whose components are replaced.
 * @param[in] desc [const EnvelopeDescriptor&] Descriptor whose source envelope supplies the components.
 */
void populatePanelFromEnvelope( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc );

/**
 * @brief Loads the files an envelope's `load` and `time load` terms name, so it can be evaluated on the host.
 * Does nothing when no term is file-backed.
 * @param[in,out] env [Envelope&] Envelope whose spatial and temporal caches are filled.
 * @param[in,out] filehandler [FileHandler&] File handler that resolves and reads the paths.
 * @param[in] dim [const Envelope::Dimensions&] Grid geometry that sizes the spatial caches.
 * @param[out] error [std::string&] Receives the reason when a file cannot be read.
 * @return [bool] true when every file loaded.
 */
bool loadEnvelopeFiles( Envelope& env, FileHandler& filehandler, const Envelope::Dimensions& dim, std::string& error );

/**
 * @brief Downloads the selected target's current matrix data into
 * p.matrix_snapshot, so the preview shows the live state when no envelope
 * components are defined.
 * A complex or real device target is copied through getHostVector(), which
 * downloads it; a real target is widened to complex with a zero imaginary part
 * and flagged so the preview knows it is showing reals.
 * @param[in,out] p [EnvelopeEditorPanel&] Panel receiving the snapshot.
 * @param[in] desc [const EnvelopeDescriptor&] Descriptor of the target matrix to download.
 */
void loadMatrixSnapshot( EnvelopeEditorPanel& p, const EnvelopeDescriptor& desc );

/**
 * @brief Resolve the per-component noise seed for the next rebuild (0 = roll a new one).
 * An explicit seed wins and is remembered; otherwise the previous seed is reused
 * so the overlay does not change on every rebuild, and only the first rebuild
 * draws a fresh random seed.
 * @param[in,out] ns [NoiseState&] Noise state whose seed is resolved in place.
 */
void resolveNoiseSeed( NoiseState& ns );

template <typename T>
/**
 * @brief Applies one component's noise overlay to a W×H buffer, complex or real.
 *
 * Only noise-layer components reach here; regular layers never carry noise.
 * Noise comes from the shared Philox host RNG (Compute::Host::RNG), the same
 * generator the solver uses on the device.
 * @tparam T Buffer element type, a complex or real scalar.
 * @param[in] ns [const NoiseState&] Noise settings of the component.
 * @param[in,out] buf [T*] Row-major buffer of W x H elements, modified in place.
 * @param[in] W [size_t] Buffer width in cells.
 * @param[in] H [size_t] Buffer height in cells.
 * @param[in] dx [Type::real] Cell spacing along x.
 * @param[in] dy [Type::real] Cell spacing along y.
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
 * layers contribute.
 * @tparam T Buffer element type, a complex or real scalar.
 * @param[in] comps [const std::vector<SpatialComponentEdit>&] Spatial components; only noise-layer entries are applied.
 * @param[in,out] buf [T*] Row-major buffer of W x H elements, modified in place.
 * @param[in] W [size_t] Buffer width in cells.
 * @param[in] H [size_t] Buffer height in cells.
 * @param[in] dx [Type::real] Cell spacing along x.
 * @param[in] dy [Type::real] Cell spacing along y.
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
 * @param[in] name [const std::string&] Temporal type name, one of temporalNames().
 * @return [int] Type index, or 0 (constant) when the name is unknown.
 */
inline int temporalTypeFromString( const std::string& name ) {
    for ( int i = 0; i < 4; i++ )
        if ( name == temporalNames()[(std::size_t)i] ) return i;
    return 0;
}

/**
 * @brief Temporal index → type name (index clamped to the constant default).
 * @param[in] idx [int] Temporal type index; out-of-range values select 0.
 * @return [const char*] Type name from temporalNames().
 */
inline const char* temporalTypeToString( int idx ) {
    return ( idx >= 0 && idx < 4 ) ? temporalNames()[(std::size_t)idx] : temporalNames()[0];
}

}

#endif
