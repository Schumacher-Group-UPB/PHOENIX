#pragma once

/**
 * @file stencil_emitter.hpp
 * @brief Built-in derivative stencils: the registry and the body expander.
 *
 * The physics bodies in `systems/*.system` are verbatim Slang. A stencil call
 * such as `hamilton_2d(in(psi), i, m_eff_scaled)` is MACRO-LIKE sugar: it is
 * expanded to plain `in_psi[i + ...]` text here, before the skeleton is
 * emitted, so
 *   - the sequential path compiles exactly the expression a hand-written body
 *     would have (no helper call, no runtime cost), and
 *   - the fused-RK emitter's `in_psi[...]` -> groupshared-tile rewrite sees the
 *     expanded accesses and keeps working.
 *
 * A real Slang prelude function could not do the second point: it would take a
 * StructuredBuffer and read the GLOBAL buffer instead of the per-stage tile.
 *
 * The generic names default to the solver's `--solver hamilton <name>` choice:
 *   hamilton_2d(in(m), i, prefactor)        -- selected kinetic Hamiltonian
 *   derivative_stencil_2d(in(m), i)         -- selected Laplacian
 * A concrete name (e.g. `derivative_stencil_2d_9cell_4th`) is exactly that
 * stencil and ignores the runtime selector, so a custom system can pin its own.
 *
 * Host-only and backend-neutral (string generation only).
 */

#include <string>
#include <vector>

namespace PHOENIX::DSL {

/** @brief The selectable generic 2D Laplacian behind `hamilton_2d` / `derivative_stencil_2d`. */
bool isHamiltonianStencilName( const std::string& name );

/** @brief Canonical selector spelling ("5cell" / "9cell" / "9cell4th"), or "" when invalid. */
std::string canonicalHamiltonianStencil( const std::string& name );

/** @brief Canonical selectors, default first. */
const std::vector<std::string>& hamiltonianStencilNames();

/** @brief True for a built-in stencil call name (generic or concrete). */
bool isStencilFunction( const std::string& name );

/**
 * @brief Neighbour radius of a concrete stencil name, or the largest radius of
 *        the selectable variants for a generic name. 0 when unknown.
 */
int stencilRadius( const std::string& name );

/** @brief The result of expanding every built-in stencil call in a body. */
struct StencilExpansion {
    std::string body;                  ///< body with every call replaced by its expression
    std::vector<std::string> scalars;  ///< built-in scalars the expansion introduced
};

/**
 * @brief Expand every built-in stencil call in @p body.
 *
 * @param body                 accessor-rewritten Slang body (`in(psi)` already
 *                             `in_psi`); comments and string literals are
 *                             skipped.
 * @param hamiltonian_stencil  selector used for the generic names; a concrete
 *                             name in the body is unaffected.
 * @throws std::runtime_error on a malformed call (wrong arity, non-identifier
 *         buffer argument, missing index) or an unknown selector.
 */
StencilExpansion expandStencilCalls( const std::string& body,
                                     const std::string& hamiltonian_stencil = "5cell" );

/**
 * @brief Expand every built-in stencil call in @p body to a TYPED ZERO.
 *
 * Used by the SSFM `auto` block: the operator split needs the space-diagonal
 * part of the compute RHS only, so every derivative/stencil term is removed.
 * Each call is replaced by `<buf>[i] - <buf>[i]` (a complex zero of the
 * buffer's own element type), so no neighbour is ever read (the SSFM kernels
 * are full-grid with halo 0) and no precision literal has to be invented.
 *
 * @param body                 accessor-rewritten Slang body (`in(psi)` already
 *                             `in_psi`); comments and string literals are
 *                             skipped.
 * @param hamiltonian_stencil  selector used to validate generic calls.
 * @throws std::runtime_error on a malformed call or an unknown selector.
 */
std::string zeroStencilCalls( const std::string& body,
                              const std::string& hamiltonian_stencil = "5cell" );

/**
 * @brief Replace every non-centre read of the named buffers with a typed zero.
 *
 * `name[i]` (exactly the centre index) is kept; `name[i + 1]`,
 * `name[i - row_stride]`, ... become `name[i] - name[i]`. Comments, string
 * literals and `.member` accesses are skipped. Used by the SSFM `auto` block to
 * drop hand-written neighbour reads (a cross-Hamiltonian written inline, say)
 * the same way it drops built-in stencil calls.
 */
std::string zeroNeighbourReads( const std::string& body, const std::vector<std::string>& names );

/**
 * @brief Maximum neighbour radius of every stencil call in @p body.
 * @return 0 when the body contains no built-in stencil call.
 */
int maxStencilRadius( const std::string& body,
                      const std::string& hamiltonian_stencil = "5cell" );

/** @brief True when @p body references any built-in stencil call. */
bool usesStencilFunction( const std::string& body );

} // namespace PHOENIX::DSL
