#pragma once

/**
 * @file envelope_emitter.hpp
 * @brief Single source of truth for the spatial-envelope computation.
 *
 * The envelope math lives ONCE, as generated Slang. From one `EnvSlotSpec`
 * (see dsl/kernel_format.hpp) this module emits a file-scope helper
 *
 *     <C> phx_env_<slot>(int idx, int ox, int oy, <R> t)
 *
 * that decodes the layer/cell from the linear `idx`, maps it to a global grid
 * coordinate, applies the term's gaussian/ring/charge/momentum math and the
 * movement at time `t`, and returns the layer's value. It is consumed in two
 * places and nothing else:
 *
 *   - INLINE: `emitKernel` rewrites the physics body's `<slot>[expr]` reads to
 *     `phx_env_<slot>(expr, phx_env_origin[0], phx_env_origin[1], t)`.
 *   - CACHED: a `Family::EnvelopeFill` kernel calls the SAME helper to
 *     materialize the whole cached matrix once.
 *
 * Because both render the same spec, the cached matrix and the device-inlined
 * computation can never disagree.
 */

#include <string>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

/** @brief Kernel binding name of the per-subgrid padded-cell origin (2x int32). */
inline constexpr const char* kEnvelopeOriginBinding = "phx_env_origin";

/** @brief Which layers a generated envelope helper emits. */
enum class EnvLayerFilter {
    All,      ///< every layer (an inline layer computes, a cached layer returns `cache[idx]`).
    CachedOnly ///< only the non-inline layers (the device fill kernel's helper).
};

/** @brief The real type name the helper computes in for an element type. */
std::string envelopeRealType( VectorType elem );

/**
 * @brief Emit the file-scope helper for one envelope slot.
 * @param slot       the slot's layers/terms (already collapsed by finalizeLayers).
 * @param geo        the grid geometry the helper decodes into.
 * @param elem       the resolved device element type of the target matrix.
 * @param with_cache when true the helper takes the (cached) matrix as a
 *                   `StructuredBuffer` parameter and returns `cache[idx]` for
 *                   the cached layers (the per-layer hybrid).
 * @param filter     which layers to emit (All vs the fill kernel's CachedOnly).
 * @return           the Slang source of `phx_env_<slot>(...)`, or empty when
 *                   the slot has no layers.
 */
std::string emitEnvelopeFunction( const EnvSlotSpec& slot, const EnvGeometry& geo, VectorType elem,
                                  bool with_cache = false,
                                  EnvLayerFilter filter = EnvLayerFilter::All );

/**
 * @brief The inline call expression for a slot read: `phx_env_<slot>(expr, ...)`.
 * @param slot        the slot name.
 * @param index_expr  the original linear index expression (`i + k*stage_stride`).
 * @param with_cache  append the matrix argument (hybrid slots).
 */
std::string envelopeCallExpression( const std::string& slot, const std::string& index_expr,
                                    bool with_cache = false );

/**
 * @brief Rewrite a kernel body's `<slot>[expr]` reads into helper calls and
 *        return the generated helper prelude.
 *
 * For every slot in @p cfg.env_slots the body's reads are replaced and the
 * slot's matrix input (if declared) is dropped from @p src.inputs; the shared
 * `phx_env_origin` input and the `t` scalar are added as needed. The caller is
 * expected to feed the returned prelude through `EmitConfig::env_prelude` so
 * `emitSkeleton` writes it ahead of the entry point.
 *
 * @param src  the DSL source to rewrite IN PLACE.
 * @param cfg  the emission config (carries env_slots / env_geometry / ceiling).
 * @return     the concatenated helper definitions (empty when no slots).
 * @throws std::runtime_error when a device slot is read in an unsupported form.
 */
std::string injectEnvelopeCompute( DslSource& src, const EmitConfig& cfg );

} // namespace PHOENIX::DSL
