/**
 * @file guard_eval.cpp
 * @brief Evaluates a document's guard expressions into a name-to-0|1 map.
 */

#include "system/definition/guard_eval.hpp"

#include <cmath>
#include <cstdlib>
#include <set>
#include <vector>

#include "system/definition/formula_eval.hpp"

namespace PHOENIX::System {

namespace {

/**
 * @brief Forward declaration of evalNum(), defined below.
 * @param[in] doc [const SystemDocument&] System document supplying matrix and envelope declarations.
 * @param[in] e [const ExprAst&] Expression node to evaluate.
 * @param[in] ctx [const GuardEvalContext&] Resolvers for parameters, matrix presence and envelope contents.
 * @param[in] guard_lookup [const std::function<bool( const std::string&, int& )>&] Resolver for already-evaluated guards: writes the guard value and returns true when the name is a guard; may be empty.
 * @return [double] Numeric value of @p e; booleans are 1 or 0.
 */
double evalNum( const SystemDocument& doc, const ExprAst& e, const GuardEvalContext& ctx,
                const std::function<bool( const std::string&, int& )>& guard_lookup );

/**
 * @brief True when `name` is declared with `& envelope`.
 * @param[in] doc [const SystemDocument&] System document supplying matrix and envelope declarations.
 * @param[in] name [const std::string&] Identifier text.
 * @return [bool] True when @p name is declared as an envelope matrix.
 */
bool isEnvelopeSlot( const SystemDocument& doc, const std::string& name ) {
    return doc.isEnvelopeMatrix( name );
}

/**
 * @brief True when `name` names a declared matrix.
 * @param[in] doc [const SystemDocument&] System document supplying matrix and envelope declarations.
 * @param[in] name [const std::string&] Identifier text.
 * @return [bool] True when @p name is a declared matrix.
 */
bool isMatrix( const SystemDocument& doc, const std::string& name ) {
    return doc.findMatrix( name ) >= 0;
}

/**
 * @brief Asks the context whether the matrix is active; absent resolver counts as false.
 * @param[in] ctx [const GuardEvalContext&] Resolvers for parameters, matrix presence and envelope contents.
 * @param[in] name [const std::string&] Identifier text.
 * @return [bool] True when the resolver exists and reports the matrix active.
 */
bool matrixPresent( const GuardEvalContext& ctx, const std::string& name ) {
    return ctx.matrix_present && ctx.matrix_present( name );
}

/**
 * @brief Asks the context whether the envelope has components; absent resolver counts as false.
 * @param[in] ctx [const GuardEvalContext&] Resolvers for parameters, matrix presence and envelope contents.
 * @param[in] name [const std::string&] Identifier text.
 * @return [bool] True when the resolver exists and reports the envelope as having components.
 */
bool envelopeNonempty( const GuardEvalContext& ctx, const std::string& name ) {
    return ctx.envelope_nonempty && ctx.envelope_nonempty( name );
}

/**
 * @brief Evaluates `x empty`, preferring the envelope view when the name is one.
 * @param[in] doc [const SystemDocument&] System document supplying matrix and envelope declarations.
 * @param[in] ctx [const GuardEvalContext&] Resolvers for parameters, matrix presence and envelope contents.
 * @param[in] name [const std::string&] Identifier text.
 * @return [bool] True when the named matrix or envelope is absent or empty; true for an unknown name.
 */
bool isEmpty( const SystemDocument& doc, const GuardEvalContext& ctx, const std::string& name ) {
    if ( isEnvelopeSlot( doc, name ) ) return !envelopeNonempty( ctx, name );
    if ( isMatrix( doc, name ) )       return !matrixPresent( ctx, name );
    return true;
}

/**
 * @brief Evaluates a bare identifier as a presence test.
 * Probes matrix, then envelope slot, then parameter, then already-evaluated
 * guard; the first resolver that knows the name decides.
 * @param[in] doc [const SystemDocument&] System document supplying matrix and envelope declarations.
 * @param[in] ctx [const GuardEvalContext&] Resolvers for parameters, matrix presence and envelope contents.
 * @param[in] guard_lookup [const std::function<bool( const std::string&, int& )>&] Resolver for already-evaluated guards: writes the guard value and returns true when the name is a guard; may be empty.
 * @param[in] name [const std::string&] Identifier text.
 * @return [bool] True when the name resolves to a present matrix, a non-empty envelope, a non-zero parameter or a non-zero guard; false for any other name.
 */
bool isPresent( const SystemDocument& doc, const GuardEvalContext& ctx,
                const std::function<bool( const std::string&, int& )>& guard_lookup,
                const std::string& name ) {
    if ( isMatrix( doc, name ) )       return matrixPresent( ctx, name );
    if ( isEnvelopeSlot( doc, name ) ) return envelopeNonempty( ctx, name );
    double v = 0.0;
    if ( ctx.parameter && ctx.parameter( name, v ) ) return v != 0.0;
    int g = 0;
    if ( guard_lookup && guard_lookup( name, g ) ) return g != 0;
    return false;
}

/**
 * @brief Evaluates an identifier used in numeric position.
 * Unlike the presence test, parameters and guards are probed before the matrix
 * and envelope namespaces, so a declared parameter shadows a same-named matrix.
 * @param[in] doc [const SystemDocument&] System document supplying matrix and envelope declarations.
 * @param[in] ctx [const GuardEvalContext&] Resolvers for parameters, matrix presence and envelope contents.
 * @param[in] guard_lookup [const std::function<bool( const std::string&, int& )>&] Resolver for already-evaluated guards: writes the guard value and returns true when the name is a guard; may be empty.
 * @param[in] name [const std::string&] Identifier text.
 * @return [double] Numeric value of the identifier.
 */
double evalIdentifier( const SystemDocument& doc, const GuardEvalContext& ctx,
                       const std::function<bool( const std::string&, int& )>& guard_lookup,
                       const std::string& name ) {
    double v = 0.0;
    if ( ctx.parameter && ctx.parameter( name, v ) ) return v;
    int g = 0;
    if ( guard_lookup && guard_lookup( name, g ) ) return (double)g;
    if ( isMatrix( doc, name ) )       return matrixPresent( ctx, name ) ? 1.0 : 0.0;
    if ( isEnvelopeSlot( doc, name ) ) return envelopeNonempty( ctx, name ) ? 1.0 : 0.0;
    return 0.0;
}

/**
 * @brief Recursively evaluates one expression node to a double.
 * Booleans are 1/0 throughout. `and` / `or` are not short-circuited: there are no
 * side effects, and a single evaluation path keeps every node kind uniform.
 * @param[in] doc [const SystemDocument&] System document supplying matrix and envelope declarations.
 * @param[in] e [const ExprAst&] Expression node to evaluate.
 * @param[in] ctx [const GuardEvalContext&] Resolvers for parameters, matrix presence and envelope contents.
 * @param[in] guard_lookup [const std::function<bool( const std::string&, int& )>&] Resolver for already-evaluated guards: writes the guard value and returns true when the name is a guard; may be empty.
 * @return [double] Numeric value of @p e; booleans are 1 or 0.
 */
double evalNum( const SystemDocument& doc, const ExprAst& e, const GuardEvalContext& ctx,
                const std::function<bool( const std::string&, int& )>& guard_lookup ) {
    switch ( e.kind ) {
        case ExprAst::Kind::Number:
            return std::strtod( e.text.c_str(), nullptr );
        case ExprAst::Kind::Identifier:
            return evalIdentifier( doc, ctx, guard_lookup, e.text );
        case ExprAst::Kind::Unary: {
            if ( e.children.empty() ) return 0.0;
            const double v = evalNum( doc, e.children[0], ctx, guard_lookup );
            if ( e.op == "not" ) return v == 0.0 ? 1.0 : 0.0;
            if ( e.op == "-" )   return -v;
            return v;
        }
        case ExprAst::Kind::Binary: {
            if ( e.children.size() != 2 ) return 0.0;
            if ( e.op == "and" )
                return ( evalNum( doc, e.children[0], ctx, guard_lookup ) != 0.0
                      && evalNum( doc, e.children[1], ctx, guard_lookup ) != 0.0 ) ? 1.0 : 0.0;
            if ( e.op == "or" )
                return ( evalNum( doc, e.children[0], ctx, guard_lookup ) != 0.0
                      || evalNum( doc, e.children[1], ctx, guard_lookup ) != 0.0 ) ? 1.0 : 0.0;
            const double a = evalNum( doc, e.children[0], ctx, guard_lookup );
            const double b = evalNum( doc, e.children[1], ctx, guard_lookup );
            if ( e.op == "+" )  return a + b;
            if ( e.op == "-" )  return a - b;
            if ( e.op == "*" )  return a * b;
            if ( e.op == "/" )  return a / b;
            if ( e.op == "^" )  return std::pow( a, b );
            if ( e.op == "==" ) return a == b ? 1.0 : 0.0;
            if ( e.op == "!=" ) return a != b ? 1.0 : 0.0;
            if ( e.op == "<" )  return a < b ? 1.0 : 0.0;
            if ( e.op == "<=" ) return a <= b ? 1.0 : 0.0;
            if ( e.op == ">" )  return a > b ? 1.0 : 0.0;
            if ( e.op == ">=" ) return a >= b ? 1.0 : 0.0;
            return 0.0;
        }
        case ExprAst::Kind::Call: {
            std::vector<double> args;
            args.reserve( e.children.size() );
            for ( const ExprAst& c : e.children ) args.push_back( evalNum( doc, c, ctx, guard_lookup ) );
            try {
                return detail::evalFormulaCall( e.text, args );
            } catch ( const std::exception& ) {
                return 0.0;
            }
        }
        case ExprAst::Kind::Empty:
            return isEmpty( doc, ctx, e.text ) ? 1.0 : 0.0;
        case ExprAst::Kind::NotEmpty:
            return isEmpty( doc, ctx, e.text ) ? 0.0 : 1.0;
        case ExprAst::Kind::Present:
            return isPresent( doc, ctx, guard_lookup, e.text ) ? 1.0 : 0.0;
    }
    return 0.0;
}

}

bool evaluateGuardExpr( const SystemDocument& doc, const ExprAst& expr,
                        const GuardEvalContext& ctx,
                        const std::function<bool( const std::string&, int& )>& guard_lookup ) {
    return evalNum( doc, expr, ctx, guard_lookup ) != 0.0;
}

std::map<std::string, int> evaluateGuards( const SystemDocument& doc,
                                           const GuardEvalContext& ctx ) {
    std::map<std::string, int> values;
    std::set<std::string> in_progress;

    std::function<int( const GuardDecl& )> eval_guard;

    GuardEvalContext local = ctx;
    if ( !local.matrix_present ) {
        local.matrix_present = [&]( const std::string& name ) -> bool {
            const int mi = doc.findMatrix( name );
            if ( mi < 0 ) return false;
            const MatrixDecl& m = doc.matrices[(std::size_t)mi];
            if ( !m.only_when ) return true;
            const int gi = doc.findGuard( *m.only_when );
            if ( gi < 0 ) return true;
            return eval_guard( doc.guards[(std::size_t)gi] ) != 0;
        };
    }

    const auto guard_lookup = [&]( const std::string& name, int& out ) -> bool {
        const int gi = doc.findGuard( name );
        if ( gi < 0 ) return false;
        out = eval_guard( doc.guards[(std::size_t)gi] );
        return true;
    };

    eval_guard = [&]( const GuardDecl& g ) -> int {
        const auto it = values.find( g.name );
        if ( it != values.end() ) return it->second;
        if ( in_progress.count( g.name ) ) return 0;
        in_progress.insert( g.name );
        const int v = evaluateGuardExpr( doc, g.expr, local, guard_lookup ) ? 1 : 0;
        in_progress.erase( g.name );
        values[g.name] = v;
        return v;
    };

    for ( const GuardDecl& g : doc.guards ) eval_guard( g );
    return values;
}

}
