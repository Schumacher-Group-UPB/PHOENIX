#pragma once

/**
 * @file kernel_binding.hpp
 * @brief Kernel accessor resolution (`in()` / `out()`) and the
 *        system-document -> DSL emitter bridge.
 *
 * A `KernelBlock` in a `SystemDocument` stores a verbatim Slang body that binds
 * matrices through `in(<matrix>)` / `out(<matrix>)` accessors plus bare
 * references to auxiliary/input matrices. The DSL emitter, however, consumes a
 * `DslSource`: explicit input/output matrix declarations and scalar
 * declarations, with the body using plain binding names.
 *
 * This module performs that translation at codegen time (never per step):
 *   - `in(m)`  -> input matrix binding `in_<m>`;
 *   - `out(m)` -> output matrix binding `out_<m>`;
 *   - a bare matrix reference stays bound under the matrix's own name;
 *   - every catalog scalar and every declared system parameter the body
 *     references is declared with its type union.
 *
 * The binding-name convention (`in_<m>` / `out_<m>`) is what lets the dispatcher
 * resolve the SAME declared state matrix to two different concrete buffers: the
 * current/buffer for `in` and the k-stage for `out`.
 *
 * Host-only and backend-neutral.
 */

#include <map>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"
#include "dsl/summation_emitter.hpp"
#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/** @brief One solver scalar: its name and declared precision union (highest-first). */
struct ScalarTypeEntry {
    std::string name;                 ///< Scalar name as referenced by a kernel body.
    std::vector<DSL::VectorType> types; ///< Declared precision union, highest-first.
};

/**
 * @brief The host-provided catalog of solver scalars.
 *
 * Derived from the built-in table (builtin_scalars.hpp), so it mirrors
 * `KernelRuntime::scalarValue()` by construction: every name here is resolvable
 * by that function (or baked, like `w`). System-declared parameters are not in
 * the catalog; the kernel binding declares them from the document.
 */
struct ScalarCatalog {
    std::vector<ScalarTypeEntry> entries; ///< The catalog entries.

    /** @brief The entry named `name`, or nullptr. */
    const ScalarTypeEntry* find( const std::string& name ) const {
        for ( const ScalarTypeEntry& e : entries )
            if ( e.name == name ) return &e;
        return nullptr;
    }
};

/**
 * @brief The solver's scalar catalog: the kernel-visible built-ins in table
 *        order, followed by the legacy `n_pumps` / `n_pulses` / `n_potentials`.
 */
const ScalarCatalog& solverScalarCatalog();

/** @brief `in(<m>)` / `out(<m>)` -> the emitted binding name. */
inline std::string accessorBindingName( const std::string& matrix, bool output ) {
    return ( output ? "out_" : "in_" ) + matrix;
}

/**
 * @brief Rewrite every `in(<m>)` / `out(<m>)` accessor in a verbatim body to its
 *        binding name. Comments and string/char literals are left untouched.
 */
std::string rewriteKernelAccessors( const std::string& body );

/**
 * @brief Translate one named kernel block into a DSL source.
 *
 * `doc` supplies the declared matrix types; `catalog` supplies the scalar types.
 * Accessor bindings become `in_<m>` / `out_<m>` matrix declarations, bare matrix
 * references keep their name, and every referenced catalog scalar is declared.
 * The body is accessor-rewritten.
 *
 * Built-in stencil calls are expanded here (see `dsl/stencil_emitter.hpp`):
 * `hamilton_2d` / `derivative_stencil_2d` resolve through
 * @p hamiltonian_stencil; concrete `derivative_stencil_*` names are exact. The
 * built-in scalars the expansion introduces are declared from the catalog in
 * catalog order. Built-in stencils are only legal in the Compute (RK) block
 * because the SSFM blocks are full-grid kernels without a halo and the
 * summation hook is sliced per component; a misplaced call throws.
 *
 * Never throws on a malformed document (the parser has already validated it);
 * an unknown matrix reference is skipped.
 */
DSL::DslSource dslSourceFromKernelBlock( const SystemDocument& doc, const KernelBlock& block,
                                         const ScalarCatalog& catalog,
                                         const std::string& hamiltonian_stencil = "5cell" );

/**
 * @brief Maximum halo radius required by the system's built-in stencil calls.
 *
 * Scans every kernel body (a concrete name has its own radius; the generic
 * names resolve through @p hamiltonian_stencil). Returns 1 when the system
 * uses no built-in stencil, i.e. the historical radius-1 assumption.
 */
int requiredStencilRadius( const SystemDocument& doc, const std::string& hamiltonian_stencil = "5cell" );

/**
 * @brief Fill `opts`'s summation-hook fields from the active system document's
 *        `-- Summation Hook --` for state component `component`.
 *
 * No-op when there is no hook or the hook is empty. `guard_defines` (the
 * evaluated guard map) filters the hook's matrix inputs: an input whose matrix is
 * not allocated is not declared, so the hook body's `#if` must gate its use. The
 * emitter selects only the statements writing `out(<component>)`, so one
 * system-wide hook can feed several per-component summation kernels.
 */
void applySummationHook( const SystemDocument& doc, const ScalarCatalog& catalog,
                         const std::map<std::string, int>& guard_defines,
                         const std::string& component, DSL::SummationOptions& opts );

} // namespace PHOENIX::System
