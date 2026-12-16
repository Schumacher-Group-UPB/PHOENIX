#pragma once

/**
 * @file stencil_emitter.hpp
 * @brief Built-in derivative stencils: the registry and the body expander.
 *
 * A stencil call such as `hamilton_2d(in(psi), i, m_eff_scaled)` is macro-like
 * sugar, expanded to plain `in_psi[i + ...]` text before the skeleton is emitted.
 * The generic names follow the solver's `--solver hamilton <name>` choice; a
 * concrete name (e.g. `derivative_stencil_2d_9cell_4th`) is exactly that stencil and
 * ignores the runtime selector.
 */

#include <string>
#include <vector>

namespace PHOENIX::DSL {

/**
 * @brief True when @p name is a recognised Hamiltonian stencil selector spelling.
 * @param[in] name [const std::string&] Selector spelling to test.
 * @return [bool] True when @p name canonicalises to one of the Hamiltonian stencil selectors.
 */
bool isHamiltonianStencilName( const std::string& name );

/**
 * @brief Canonical selector spelling ("5cell" / "9cell" / "9cell4th"), or "" when invalid.
 * @param[in] name [const std::string&] Selector spelling; case-insensitive, with aliases such as "5", "5point", "9cell_4th".
 * @return [std::string] "5cell", "9cell" or "9cell4th"; empty when @p name is not recognised.
 */
std::string canonicalHamiltonianStencil( const std::string& name );

/**
 * @brief The canonical Hamiltonian stencil selector names.
 * @return [const std::vector<std::string>&] Names "5cell", "9cell" and "9cell4th", in that order.
 */
const std::vector<std::string>& hamiltonianStencilNames();

/**
 * @brief True for a built-in stencil call name (generic or concrete).
 * @param[in] name [const std::string&] Identifier to test.
 * @return [bool] True for a concrete stencil name, the generic `derivative_stencil_2d`, or any name starting with `hamilton_2d` or `hamiltonian_2d`.
 */
bool isStencilFunction( const std::string& name );

/**
 * @brief Neighbour radius of a concrete stencil name, or the largest radius of
 *        the selectable variants for a generic name. 0 when unknown.
 * @param[in] name [const std::string&] Stencil call name.
 * @return [int] The exact radius for a concrete name, 2 for a generic 2D name, 0 when unknown.
 * @note A generic name reports the largest variant's radius so a caller that only needs a
 *       conservative bound stays correct.
 */
int stencilRadius( const std::string& name );

/**
 * @brief The result of expanding every built-in stencil call in a body.
 */
struct StencilExpansion {
    std::string body;                  ///< body with every call replaced by its expression
    std::vector<std::string> scalars;  ///< built-in scalars the expansion introduced
};

/**
 * @brief Expands every built-in stencil call in @p body.
 * Expansion rather than a prelude function, for two reasons: the sequential path
 * then compiles exactly the expression a hand-written body would have, with no
 * helper call and no runtime cost, and the fused emitter's `in_psi[...]` ->
 * groupshared-tile rewrite still sees the accesses. A prelude function would read
 * the global buffer instead of the per-stage tile.
 *
 * The selector is validated even when the body has no generic call, so a typo in the
 * `--solver hamilton` setting fails loudly instead of silently selecting the default.
 * @param[in] body [const std::string&] Accessor-rewritten Slang body (`in(psi)` already `in_psi`); comments
 *             and string literals are skipped.
 * @param[in] hamiltonian_stencil [const std::string&] Selector for the generic names; a concrete name in
 *                            the body is unaffected.
 * @throws std::runtime_error on a malformed call (wrong arity, non-identifier
 *         buffer argument, missing index) or an unknown selector.
 * @return [StencilExpansion] The rewritten body and the sorted built-in scalar names the expressions read.
 */
StencilExpansion expandStencilCalls( const std::string& body,
                                     const std::string& hamiltonian_stencil = "5cell" );

/**
 * @brief Expands every built-in stencil call in @p body to a typed zero.
 *
 * Used by the SSFM `auto` block: the operator split needs only the space-diagonal
 * part of the compute RHS, so every derivative term is removed. Each call becomes
 * `<buf>[i] - <buf>[i]` — a complex zero of the buffer's own element type — so no
 * neighbour is read (SSFM kernels are full-grid with halo 0) and no precision
 * literal has to be invented.
 * The arity and argument checks are the same as the real expansion, so a malformed call
 * fails identically in both modes. The zero is written as `buf[idx] - buf[idx]`, a typed
 * complex zero needing no neighbour read and no precision-specific literal.
 * @param[in] body [const std::string&] Accessor-rewritten Slang body.
 * @param[in] hamiltonian_stencil [const std::string&] Selector for the generic 2D Laplacian calls.
 * @throws std::runtime_error on a malformed call or an unknown selector.
 * @return [std::string] Body with each stencil call replaced by `(buf[idx] - buf[idx])`.
 */
std::string zeroStencilCalls( const std::string& body,
                              const std::string& hamiltonian_stencil = "5cell" );

/**
 * @brief Replaces every non-centre read of the named buffers with a typed zero.
 *
 * `name[i]` (exactly the centre index) is kept; `name[i + 1]`, `name[i -
 * row_stride]`, ... become `name[i] - name[i]`. Comments, string literals and
 * `.member` accesses are skipped. The SSFM `auto` block uses this to drop
 * hand-written neighbour reads, such as a cross-Hamiltonian written inline, the
 * same way it drops built-in stencil calls.
 * @param[in] body [const std::string&] Slang body.
 * @param[in] names [const std::vector<std::string>&] Buffers whose non-`i` reads are zeroed.
 * @return [std::string] Body with each non-centre read of the named buffers replaced by `(name[i] - name[i])`.
 * @note A `.member` access is never a buffer read, so the dot and the member name are
 *       copied verbatim and a member named like a buffer is left alone.
 */
std::string zeroNeighbourReads( const std::string& body, const std::vector<std::string>& names );

/**
 * @brief The largest halo radius among the stencil calls in @p body.
 * @param[in] body [const std::string&] Accessor-rewritten Slang body.
 * @param[in] hamiltonian_stencil [const std::string&] Selector resolving the generic 2D Laplacian names; must be a valid selector.
 * @throws std::runtime_error When @p hamiltonian_stencil is not a valid selector.
 * @return [int] 0 when the body contains no built-in stencil call.
 */
int maxStencilRadius( const std::string& body,
                      const std::string& hamiltonian_stencil = "5cell" );

/**
 * @brief True when @p body references any built-in stencil call.
 * @param[in] body [const std::string&] Slang body.
 * @return [bool] True when the body contains at least one call to a built-in stencil.
 */
bool usesStencilFunction( const std::string& body );

}
