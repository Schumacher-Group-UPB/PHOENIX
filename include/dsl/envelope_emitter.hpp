#pragma once

/**
 * @file envelope_emitter.hpp
 * @brief Single source of truth for the spatial-envelope computation.
 *
 * The envelope math is emitted once as Slang and rendered from the same spec for
 * both the inlined read path and the cached-matrix fill kernel.
 */

#include <string>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

inline constexpr const char* kEnvelopeOriginBinding = "phx_env_origin"; ///< Kernel binding name of the per-subgrid padded-cell origin (2x int32).
inline constexpr const char* kEnvelopeCellsBinding = "phx_env_cells"; ///< Kernel binding name of the per-cell global (column, row) map of a refinement level's atlas (2x int32 per padded cell; -1 marks an unused cell).

/**
 * @brief Which layers a generated envelope helper emits.
 */
enum class EnvLayerFilter {
    All,      ///< every layer (an inline layer computes, a cached layer returns `cache[idx]`).
    CachedOnly ///< only the non-inline layers (the device fill kernel's helper).
};

/**
 * @brief The real type name the helper computes in for an element type.
 * @param[in] elem [VectorType] Element type of the envelope slot.
 * @return [std::string] "double" for 64-bit element types and unrecognised ones, "float" otherwise.
 */
std::string envelopeRealType( VectorType elem );

/**
 * @brief Emits the file-scope `phx_env_<slot>()` helper for one envelope slot.
 * @param[in] slot [const EnvSlotSpec&] The slot's layers and terms, already collapsed by finalizeLayers.
 * @param[in] geo [const EnvGeometry&] Envelope grid geometry baked into the helper as literals.
 * @param[in] elem [VectorType] Element type of the slot; selects the real type the helper computes in.
 * @param[in] with_cache [bool] When true the helper takes the cached matrix as a
 *        `StructuredBuffer` parameter and returns `cache[idx]` for cached layers.
 * @note For `geo.level > 0` the helper takes the `phx_env_cells` buffer as its last parameter and ignores the origin
 *       arguments (see EnvGeometry). For `geo.level == 0` a decoded node beyond the grid on a periodic axis
 *       (`geo.periodic_x`, `geo.periodic_y`) is wrapped into `[0, N)` before the coordinate is formed.
 * @param[in] filter [EnvLayerFilter] Which layers to emit; the device fill kernel asks for CachedOnly.
 * @return [std::string] The Slang source of the helper, or empty when the slot has no layers.
 */
std::string emitEnvelopeFunction( const EnvSlotSpec& slot, const EnvGeometry& geo, VectorType elem,
                                  bool with_cache = false,
                                  EnvLayerFilter filter = EnvLayerFilter::All );

/**
 * @brief The helper call for one slot read, optionally passing the slot as the cache.
 * @param[in] slot [const std::string&] Slot name; the helper is named `phx_env_<slot>`.
 * @param[in] index_expr [const std::string&] The original linear index expression (`i + k*stage_stride`).
 * @param[in] with_cache [bool] Appends the matrix argument, for hybrid slots.
 * @param[in] with_cells [bool] Appends the `phx_env_cells` argument, for the helpers of a refinement level.
 * @return [std::string] Call expression text.
 */
std::string envelopeCallExpression( const std::string& slot, const std::string& index_expr,
                                    bool with_cache = false, bool with_cells = false );

/**
 * @brief Rewrites a kernel body's `<slot>[expr]` reads into helper calls.
 *
 * Each rewritten slot's declared matrix input is dropped from @p src, and the
 * shared `phx_env_origin` input and the `t` scalar are added as needed.
 * A fully-inline slot must leave no reference to its matrix behind, so the input is
 * dropped and a leftover bare or member reference is an error; a hybrid slot keeps the
 * matrix because it is the cache argument. Once any slot was rewritten, the `origin`
 * input matrix and the `t` scalar are injected when absent, since every helper needs
 * them; for `cfg.env_geometry.level > 0` the `phx_env_cells` input is injected as well.
 * @param[in,out] src [DslSource&] The DSL source to rewrite in place.
 * @param[in] cfg [const EmitConfig&] Carries env_slots, env_geometry and the ceiling.
 * @throws std::runtime_error When a fully-inline slot is still referenced other than as `<slot>[...]`.
 * @return [std::string] The concatenated helper definitions, empty when there are no slots;
 *         the caller feeds them through `EmitConfig::env_prelude`.
 */
std::string injectEnvelopeCompute( DslSource& src, const EmitConfig& cfg );

}
