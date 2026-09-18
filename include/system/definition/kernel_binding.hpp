#pragma once

// C1 subplan 06 — kernel accessor resolution (`in()` / `out()`) and the
// system-document -> DSL emitter bridge.
//
// A `KernelBlock` in a `SystemDocument` stores a verbatim Slang body that binds
// matrices through `in(<matrix>)` / `out(<matrix>)` accessors (D-C1-43) plus
// bare references to auxiliary/input matrices. The DSL emitter, however,
// consumes a `DslSource`: explicit input/output matrix declarations and scalar
// declarations, with the body using plain binding names.
//
// This module performs that translation at codegen time (never per step):
//   * `in(m)`  -> input matrix binding `in_<m>`
//   * `out(m)` -> output matrix binding `out_<m>`
//   * a bare matrix reference stays bound under the matrix's own name
//   * every catalog scalar the body references is declared with its type union
//
// The binding-name convention (`in_<m>` / `out_<m>`) is what lets the dispatcher
// resolve the SAME declared state matrix to two different concrete buffers: the
// current/buffer for `in` and the k-stage for `out` (subplan 06 step 4).
//
// Host-only and backend-neutral.

#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"
#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

// One solver scalar: its name and declared precision union (highest-first).
struct ScalarTypeEntry {
    std::string name;
    std::vector<DSL::VectorType> types;
};

// The host-provided catalog of solver scalars. Mirrors
// `KernelRuntime::scalarValue()`: every name here must be resolvable by that
// function (or be baked, like `w`), and every scalar a kernel body references
// must appear here or the emitted source leaves it undefined.
struct ScalarCatalog {
    std::vector<ScalarTypeEntry> entries;

    const ScalarTypeEntry* find( const std::string& name ) const {
        for ( const ScalarTypeEntry& e : entries )
            if ( e.name == name ) return &e;
        return nullptr;
    }
};

// The solver's scalar catalog. Ordered so the GP compute kernel's scalars come
// first, in the order `kernels/dsl/gp_scalar.dsl` declares them.
const ScalarCatalog& solverScalarCatalog();

// `in(<m>)` / `out(<m>)` -> the emitted binding name.
inline std::string accessorBindingName( const std::string& matrix, bool output ) {
    return ( output ? "out_" : "in_" ) + matrix;
}

// Rewrite every `in(<m>)` / `out(<m>)` accessor in a verbatim body to its
// binding name. Comments and string/char literals are left untouched.
std::string rewriteKernelAccessors( const std::string& body );

// Translate one named kernel block into a DSL source. `doc` supplies the
// declared matrix types; `catalog` supplies the scalar types. Accessor bindings
// become `in_<m>` / `out_<m>` matrix declarations, bare matrix references keep
// their name, and every referenced catalog scalar is declared. The body is
// accessor-rewritten. Never throws on a malformed document (the parser has
// already validated it); an unknown matrix reference is skipped.
DSL::DslSource dslSourceFromKernelBlock( const SystemDocument& doc, const KernelBlock& block,
                                         const ScalarCatalog& catalog );

} // namespace PHOENIX::System
