// C1 subplan 05 — guard evaluation implementation.
//
// See include/system/definition/guard_eval.hpp for the model and the leaf
// disambiguation rules. Host-only and backend-neutral.

#include "system/definition/guard_eval.hpp"

#include <cmath>
#include <cstdlib>
#include <set>
#include <vector>

#include "system/definition/formula_eval.hpp"

namespace PHOENIX::System {

namespace {

// A guard expression is evaluated as a double: booleans are 1/0, arithmetic and
// comparisons behave normally. `and`/`or` are not short-circuited — there are no
// side effects and this keeps one evaluation path for every node kind.
double evalNum( const SystemDocument& doc, const ExprAst& e, const GuardEvalContext& ctx,
                const std::function<bool( const std::string&, int& )>& guard_lookup );

bool isEnvelopeSlot( const SystemDocument& doc, const std::string& name ) {
    // C1 subplan 19: an envelope is an `& envelope` matrix, so the slot and the
    // matrix share the name. `empty` / `not empty` resolve to the envelope view.
    return doc.isEnvelopeMatrix( name );
}
bool isMatrix( const SystemDocument& doc, const std::string& name ) {
    return doc.findMatrix( name ) >= 0;
}

bool matrixPresent( const GuardEvalContext& ctx, const std::string& name ) {
    return ctx.matrix_present && ctx.matrix_present( name );
}
bool envelopeNonempty( const GuardEvalContext& ctx, const std::string& name ) {
    return ctx.envelope_nonempty && ctx.envelope_nonempty( name );
}

// `x empty`: envelope slot first (D-C1-24 / 02 correction), then matrix.
bool isEmpty( const SystemDocument& doc, const GuardEvalContext& ctx, const std::string& name ) {
    if ( isEnvelopeSlot( doc, name ) ) return !envelopeNonempty( ctx, name );
    if ( isMatrix( doc, name ) )       return !matrixPresent( ctx, name );
    return true;
}

// A bare identifier (presence test): matrix, then envelope, then parameter,
// then a previously-evaluated guard.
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

// An identifier used as a number: parameter value, guard value (1/0), matrix
// presence (1/0), envelope non-emptiness (1/0).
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
            return v; // "+"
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

} // namespace

bool evaluateGuardExpr( const SystemDocument& doc, const ExprAst& expr,
                        const GuardEvalContext& ctx,
                        const std::function<bool( const std::string&, int& )>& guard_lookup ) {
    return evalNum( doc, expr, ctx, guard_lookup ) != 0.0;
}

std::map<std::string, int> evaluateGuards( const SystemDocument& doc,
                                           const GuardEvalContext& ctx,
                                           bool dense ) {
    std::map<std::string, int> values;
    std::set<std::string> in_progress;

    // The default matrix-presence resolver needs to evaluate `only_when` guards
    // recursively, so it is bound to the memoized evaluator below.
    std::function<int( const GuardDecl& )> eval_guard;

    GuardEvalContext local = ctx;
    if ( !local.matrix_present ) {
        local.matrix_present = [&]( const std::string& name ) -> bool {
            const int mi = doc.findMatrix( name );
            if ( mi < 0 ) return false;
            if ( dense ) return true;
            const MatrixDecl& m = doc.matrices[(std::size_t)mi];
            if ( !m.only_when ) return true;
            const int gi = doc.findGuard( *m.only_when );
            if ( gi < 0 ) return true; // unknown gate: parser rejects; defensive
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
        if ( in_progress.count( g.name ) ) return 0; // reference cycle
        in_progress.insert( g.name );
        const int v = evaluateGuardExpr( doc, g.expr, local, guard_lookup ) ? 1 : 0;
        in_progress.erase( g.name );
        values[g.name] = v;
        return v;
    };

    for ( const GuardDecl& g : doc.guards ) eval_guard( g );
    return values;
}

} // namespace PHOENIX::System
