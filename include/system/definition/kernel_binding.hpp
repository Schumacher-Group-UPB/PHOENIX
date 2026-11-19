#pragma once

/**
 * @file kernel_binding.hpp
 * @brief Kernel accessor resolution (`in()` / `out()`) and the system-document to DSL
 *        emitter bridge.
 *
 * The translation happens at codegen time, never per step. The `in_<m>` / `out_<m>`
 * convention is what lets the dispatcher resolve one declared state matrix to two
 * different buffers: the current/buffer for `in` and the k-stage for `out`.
 */

#include <map>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"
#include "dsl/summation_emitter.hpp"
#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/**
 * @brief One solver scalar: its name and declared precision union (highest-first).
 */
struct ScalarTypeEntry {
    std::string name;                 ///< Scalar name as referenced by a kernel body.
    std::vector<DSL::VectorType> types; ///< Declared precision union, highest-first.
};

/**
 * @brief The host-provided catalog of solver scalars.
 * @note Derived from the built-in table, so it mirrors `KernelRuntime::scalarValue()` by
 * construction. System-declared parameters are declared from the document instead.
 */
struct ScalarCatalog {
    std::vector<ScalarTypeEntry> entries; ///< The catalog entries.

    /**
     * @brief The entry named `name`, or nullptr.
     * @param[in] name [const std::string&] Scalar name.
     * @return [const ScalarTypeEntry*] Matching entry, or nullptr.
     */
    const ScalarTypeEntry* find( const std::string& name ) const {
        for ( const ScalarTypeEntry& e : entries )
            if ( e.name == name ) return &e;
        return nullptr;
    }
};

/**
 * @brief The solver's scalar catalog: the kernel-visible built-ins in table order, followed
 * by the legacy `n_pumps` / `n_pulses` / `n_potentials`.
 * @return [const ScalarCatalog&] Catalog of solver scalars with their declared types.
 */
const ScalarCatalog& solverScalarCatalog();

/**
 * @brief `in(<m>)` / `out(<m>)` to the emitted binding name.
 * @param[in] matrix [const std::string&] Matrix name.
 * @param[in] output [bool] true for `out(<m>)`, false for `in(<m>)`.
 * @return [std::string] Binding name prefixed `out_` or `in_`.
 */
inline std::string accessorBindingName( const std::string& matrix, bool output ) {
    return ( output ? "out_" : "in_" ) + matrix;
}

/**
 * @brief Rewrite every `in(<m>)` / `out(<m>)` accessor in a verbatim body to its binding
 * name. Comments and string/char literals are left untouched.
 * @param[in] body [const std::string&] Verbatim kernel body.
 * @return [std::string] Body with each accessor replaced by its binding name.
 */
std::string rewriteKernelAccessors( const std::string& body );

/**
 * @brief Translate one named kernel block into a DSL source.
 * Stencil calls are expanded before the emitter sees the body, so the fused-RK
 * accessor rewrite and the sequential path compile the same expression a
 * hand-written body would; the scalars the expansion introduces are declared in
 * catalog order. System parameters follow in declaration order, and the parser
 * guarantees none of them shadows a built-in, so the two sets never collide.
 * @param[in] doc [const SystemDocument&] System document supplying matrices, parameters and the stencil choice.
 * @param[in] block [const KernelBlock&] Kernel block to translate.
 * @param[in] catalog [const ScalarCatalog&] Supplies the scalar types.
 * @param[in] hamiltonian_stencil [const std::string&] Resolves the generic `hamilton_2d` /
 * `derivative_stencil_2d` names.
 * @throws std::runtime_error when a built-in stencil call is misplaced or a body cannot be translated.
 * @return [DSL::DslSource] DSL source for the block.
 * @note Built-in stencils are legal only in the Compute (RK) block, because the SSFM blocks
 * are full-grid kernels without a halo and the summation hook is sliced per component; a
 * misplaced call throws. An unknown matrix reference is skipped.
 * @note For `-- Kernel SSFM Nonlinear -- auto` the block is derived from the
 *       compute block: built-in stencil calls and neighbour reads of state
 *       buffers become typed zeros, leaving only the space-diagonal RHS, which
 *       autoNonlinearBody() then advances.
 */
DSL::DslSource dslSourceFromKernelBlock( const SystemDocument& doc, const KernelBlock& block,
                                         const ScalarCatalog& catalog,
                                         const std::string& hamiltonian_stencil = "5cell" );

/**
 * @brief Largest halo radius any kernel body asks for, at least 1.
 * @param[in] doc [const SystemDocument&] System document whose kernel bodies are scanned.
 * @param[in] hamiltonian_stencil [const std::string&] Stencil name used for the generic `hamilton_2d` / `derivative_stencil_2d` calls.
 * @return [int] 1 when the system uses no built-in stencil, the historical radius-1 assumption.
 */
int requiredStencilRadius( const SystemDocument& doc, const std::string& hamiltonian_stencil = "5cell" );

/**
 * @brief Fill @p opts's summation-hook fields from the active document's
 * `-- Summation Hook --` for state component @p component.
 * A built-in stencil is rejected here because the hook is sliced per component
 * and runs after the fused stage tiles, where a stencil has no valid halo. For
 * inputs, `in`/`out` of the target itself bind to the kernel's own buffers and
 * `out(<other>)` is skipped: a per-component kernel cannot serve it.
 * @param[in] doc [const SystemDocument&] System document supplying matrices and the summation hook.
 * @param[in] catalog [const ScalarCatalog&] Scalar catalog used to type the hook's scalars.
 * @param[in] guard_defines [const std::map<std::string, int>&] Guard name to 0|1 value gating the hook's matrix inputs.
 * @param[in] component [const std::string&] State component the hook output feeds.
 * @param[in,out] opts [DSL::SummationOptions&] Receives the hook body, target, matrix inputs and scalars.
 * @throws std::runtime_error when the hook body uses a built-in stencil call.
 * @note No-op when there is no hook. @p guard_defines filters the hook's matrix inputs, so
 * the hook body's `#if` must gate an input that may not be allocated. Only the statements
 * writing `out(<component>)` are selected, so one hook can feed several kernels.
 */
void applySummationHook( const SystemDocument& doc, const ScalarCatalog& catalog,
                         const std::map<std::string, int>& guard_defines,
                         const std::string& component, DSL::SummationOptions& opts );

}

