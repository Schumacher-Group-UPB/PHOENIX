#pragma once

// C1 subplan 05 — guard evaluation (D-C1-19/21/24).
//
// A system document's `-- Guards --` section maps a user-chosen name to a
// boolean expression over declared parameters, envelope slots and matrices.
// This module evaluates every guard ONCE, at startup, into a `name -> 0|1`
// map. The map is then used to
//   * gate matrix allocation (`MatrixSlot::only_when`, subplan 04),
//   * seed the baked `#define`s the JIT emitter writes into each kernel variant
//     (subplan 05), and
//   * gate the summation hook / `regen` re-evaluation (subplan 07).
//
// There is deliberately no per-step evaluation and no hot-loop string lookup:
// the map is consumed at startup and at codegen only.
//
// Leaf resolution (the 02 correction): an envelope slot and its target matrix
// may share a name (the scalar GP system drops the `_plus` suffix). `empty` /
// `not empty` therefore resolve to the ENVELOPE SLOT when one exists, and to
// the matrix otherwise; a bare presence test and a `!= 0` comparison resolve to
// the MATRIX first. The parser (01) has already validated every symbol against
// all four namespaces, so this is a disambiguation, not an error path.
//
// Host-only and backend-neutral.

#include <functional>
#include <map>
#include <string>

#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

// Resolvers for the three leaf kinds. All are optional; a missing resolver
// makes its leaves resolve to "absent"/zero rather than throw, so a partially
// wired caller still gets a deterministic result.
struct GuardEvalContext {
    // Numeric parameter value (declared parameter or a solver-computed base
    // quantity). Returns false when the name is not a known numeric symbol.
    std::function<bool( const std::string& name, double& out )> parameter;
    // True when the named envelope slot currently has any components.
    std::function<bool( const std::string& name )> envelope_nonempty;
    // True when the named matrix is declared and active (allocated). When left
    // empty, `evaluateGuards` derives it from the declaration + `only_when`
    // (recursively, with cycle protection) and `dense`.
    std::function<bool( const std::string& name )> matrix_present;
};

// Evaluate every declared guard into `name -> 0|1`. Guards may reference other
// guards (including forward references); a reference cycle resolves to 0.
// `dense` forces every declared matrix "present" for the default
// `matrix_present` (the `-dense` allocation override).
std::map<std::string, int> evaluateGuards( const SystemDocument& doc,
                                           const GuardEvalContext& ctx,
                                           bool dense = false );

// Evaluate one expression to a boolean. `guard_lookup` resolves an
// already-evaluated guard name (returns false when unknown). Exposed for tests
// and for the emitter's hook/regen gating.
bool evaluateGuardExpr( const SystemDocument& doc, const ExprAst& expr,
                        const GuardEvalContext& ctx,
                        const std::function<bool( const std::string&, int& )>& guard_lookup );

} // namespace PHOENIX::System
