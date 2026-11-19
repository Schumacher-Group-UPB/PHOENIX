#pragma once

/**
 * @file guard_eval.hpp
 * @brief Guard evaluation.
 *
 * A document's `-- Guards --` section maps a user-chosen name to a boolean expression over
 * declared parameters, envelope slots and matrices. Every guard is evaluated once at
 * startup into a `name -> 0|1` map, which gates matrix allocation, the baked `#define`s of
 * each kernel variant, and the summation hook. There is no per-step evaluation.
 */

#include <functional>
#include <map>
#include <string>

#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/**
 * @brief Resolvers for the three leaf kinds.
 * @note All are optional; a missing resolver makes its leaves resolve to absent or zero
 * rather than throw.
 */
struct GuardEvalContext {
    std::function<bool( const std::string& name, double& out )> parameter; ///< Numeric parameter value (declared parameter or a solver-computed base quantity). Returns false when the name is not a known numeric symbol.
    std::function<bool( const std::string& name )> envelope_nonempty; ///< True when the named envelope slot currently has any components.
    std::function<bool( const std::string& name )> matrix_present; ///< True when the named matrix is declared and active (allocated). When left empty, `evaluateGuards` derives it from the declaration plus `only_when`.
};

/**
 * @brief Evaluate every declared guard into `name -> 0|1`.
 * The default `matrix_present` resolver consults `only_when` gates, so it must
 * call back into the memoised evaluator; the evaluator therefore has to exist
 * before the resolver is installed. A guard already in progress on the current
 * path is a reference cycle and resolves to 0. An unknown gate resolves to
 * present: the parser rejects it, so that branch is defensive.
 * @param[in] doc [const SystemDocument&] Document declaring the guards.
 * @param[in] ctx [const GuardEvalContext&] Leaf resolvers.
 * @return [std::map<std::string, int>] Guards keyed by name; 1 when the guard holds, 0 otherwise.
 * @note Guards may reference other guards, including forward references; a reference cycle
 * resolves to 0. An envelope slot and its target matrix may share a name, so `empty` and
 * `not empty` resolve to the slot when one exists and to the matrix otherwise.
 */
std::map<std::string, int> evaluateGuards( const SystemDocument& doc,
                                           const GuardEvalContext& ctx );

/**
 * @brief Converts one expression's numeric result to a boolean.
 * @param[in] doc [const SystemDocument&] Document supplying declared names for the expression.
 * @param[in] expr [const ExprAst&] Expression to evaluate.
 * @param[in] ctx [const GuardEvalContext&] Leaf resolvers.
 * @param[in] guard_lookup [const std::function<bool( const std::string&, int& )>&] Resolves an already-evaluated guard name, false when unknown.
 * @return [bool] true when the expression evaluates to a non-zero value.
 */
bool evaluateGuardExpr( const SystemDocument& doc, const ExprAst& expr,
                        const GuardEvalContext& ctx,
                        const std::function<bool( const std::string&, int& )>& guard_lookup );

}

