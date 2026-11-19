#pragma once

/**
 * @file formula_eval.hpp
 * @brief Derived-formula evaluation.
 *
 * Evaluates the arithmetic AST a system parser produces against a caller-supplied identifier
 * resolver, so the evaluator need not know the built-ins or the declared parameters.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/**
 * @brief The value of a formula (sub)expression: real, or complex once a complex operand
 * is involved.
 * Real operands stay plain double arithmetic, so a real formula is bit-identical to the
 * same expression written in C++; a real operand combined with a complex one acts
 * component-wise rather than through a promotion to `(x, 0)`.
 */
using FormulaValue = std::variant<double, std::complex<double>>;

/**
 * @brief Maps an identifier referenced by a derived formula to its value.
 */
using FormulaResolver = std::function<FormulaValue( const std::string& )>;

/**
 * @brief True when `v` holds the complex alternative.
 * @param[in] v [const FormulaValue&] Value to test.
 * @return [bool] true when the value is complex.
 */
inline bool isComplex( const FormulaValue& v ) {
    return std::holds_alternative<std::complex<double>>( v );
}

namespace detail {

/**
 * @brief Apply a named arithmetic function to `args` (real arguments only).
 * @param[in] fn [const std::string&] Function name, one of sqrt, exp, log, sin, cos, tan, abs, floor, ceil, pow, min, max, pi.
 * @param[in] args [const std::vector<double>&] Call arguments; the count must match the function's arity.
 * @throws std::runtime_error when the function is unknown or the argument count is wrong.
 * @return [double] Function result.
 */
inline double evalFormulaCall( const std::string& fn, const std::vector<double>& args ) {
    const auto need = [&]( std::size_t n ) {
        if ( args.size() != n )
            throw std::runtime_error( "function '" + fn + "' expects " + std::to_string( n ) + " argument(s)" );
    };
    if ( fn == "sqrt" )  { need( 1 ); return std::sqrt( args[0] ); }
    if ( fn == "exp" )   { need( 1 ); return std::exp( args[0] ); }
    if ( fn == "log" )   { need( 1 ); return std::log( args[0] ); }
    if ( fn == "sin" )   { need( 1 ); return std::sin( args[0] ); }
    if ( fn == "cos" )   { need( 1 ); return std::cos( args[0] ); }
    if ( fn == "tan" )   { need( 1 ); return std::tan( args[0] ); }
    if ( fn == "abs" )   { need( 1 ); return std::fabs( args[0] ); }
    if ( fn == "floor" ) { need( 1 ); return std::floor( args[0] ); }
    if ( fn == "ceil" )  { need( 1 ); return std::ceil( args[0] ); }
    if ( fn == "pow" )   { need( 2 ); return std::pow( args[0], args[1] ); }
    if ( fn == "min" )   { need( 2 ); return std::min( args[0], args[1] ); }
    if ( fn == "max" )   { need( 2 ); return std::max( args[0], args[1] ); }
    if ( fn == "pi" )    { need( 0 ); return 3.14159265358979323846; }
    throw std::runtime_error( "unknown function '" + fn + "'" );
}

/**
 * @brief One binary arithmetic operation.
 * Real (op) real stays double arithmetic. With one complex operand, `+ - *` and a division
 * by a real act component-wise; complex (op) complex and real / complex use
 * `std::complex<double>`. `^` is real-only.
 * @param[in] op [const std::string&] Operator, one of `+ - * / ^`.
 * @param[in] a [const FormulaValue&] Left operand.
 * @param[in] b [const FormulaValue&] Right operand.
 * @throws std::runtime_error when the operator is unsupported, or `^` is given a complex operand.
 * @return [FormulaValue] Result of the operation; complex when either operand is.
 */
inline FormulaValue evalFormulaBinary( const std::string& op, const FormulaValue& a, const FormulaValue& b ) {
    using C = std::complex<double>;
    if ( !isComplex( a ) && !isComplex( b ) ) {
        const double x = std::get<double>( a );
        const double y = std::get<double>( b );
        if ( op == "+" ) return x + y;
        if ( op == "-" ) return x - y;
        if ( op == "*" ) return x * y;
        if ( op == "/" ) return x / y;
        if ( op == "^" ) return std::pow( x, y );
        throw std::runtime_error( "unsupported operator '" + op + "'" );
    }
    if ( op == "^" ) throw std::runtime_error( "operator '^' does not accept complex operands" );
    if ( isComplex( a ) && !isComplex( b ) ) {
        const C x = std::get<C>( a );
        const double y = std::get<double>( b );
        if ( op == "+" ) return C( x.real() + y, x.imag() );
        if ( op == "-" ) return C( x.real() - y, x.imag() );
        if ( op == "*" ) return C( x.real() * y, x.imag() * y );
        if ( op == "/" ) return C( x.real() / y, x.imag() / y );
    } else if ( !isComplex( a ) && isComplex( b ) ) {
        const double x = std::get<double>( a );
        const C y = std::get<C>( b );
        if ( op == "+" ) return C( x + y.real(), y.imag() );
        if ( op == "-" ) return C( x - y.real(), -y.imag() );
        if ( op == "*" ) return C( x * y.real(), x * y.imag() );
        if ( op == "/" ) return C( x, 0.0 ) / y;
    } else {
        const C x = std::get<C>( a );
        const C y = std::get<C>( b );
        if ( op == "+" ) return x + y;
        if ( op == "-" ) return x - y;
        if ( op == "*" ) return x * y;
        if ( op == "/" ) return x / y;
    }
    throw std::runtime_error( "unsupported operator '" + op + "'" );
}

/**
 * @brief Recursively evaluate one AST node.
 * @param[in] e [const ExprAst&] Node to evaluate.
 * @param[in] resolve [const FormulaResolver&] Resolves identifier nodes to values.
 * @throws std::runtime_error on a malformed node, an unsupported operator, a function error, a complex function argument, or a presence test.
 * @return [FormulaValue] Value of the node; complex when any operand is.
 */
inline FormulaValue evalFormulaNode( const ExprAst& e, const FormulaResolver& resolve ) {
    switch ( e.kind ) {
        case ExprAst::Kind::Number:
            return std::strtod( e.text.c_str(), nullptr );
        case ExprAst::Kind::Identifier:
            return resolve( e.text );
        case ExprAst::Kind::Unary: {
            if ( e.children.empty() ) throw std::runtime_error( "malformed unary" );
            const FormulaValue v = evalFormulaNode( e.children[0], resolve );
            if ( e.op == "+" ) return v;
            if ( e.op == "-" ) {
                if ( const auto* c = std::get_if<std::complex<double>>( &v ) )
                    return std::complex<double>( -c->real(), -c->imag() );
                return -std::get<double>( v );
            }
            throw std::runtime_error( "unsupported unary operator '" + e.op + "'" );
        }
        case ExprAst::Kind::Binary: {
            if ( e.children.size() != 2 ) throw std::runtime_error( "malformed binary" );
            const FormulaValue a = evalFormulaNode( e.children[0], resolve );
            const FormulaValue b = evalFormulaNode( e.children[1], resolve );
            return evalFormulaBinary( e.op, a, b );
        }
        case ExprAst::Kind::Call: {
            std::vector<double> args;
            args.reserve( e.children.size() );
            for ( const ExprAst& c : e.children ) {
                const FormulaValue v = evalFormulaNode( c, resolve );
                if ( isComplex( v ) )
                    throw std::runtime_error( "function '" + e.text + "' does not accept complex arguments" );
                args.push_back( std::get<double>( v ) );
            }
            return evalFormulaCall( e.text, args );
        }
        case ExprAst::Kind::Empty:
        case ExprAst::Kind::NotEmpty:
        case ExprAst::Kind::Present:
            throw std::runtime_error( "presence test is not a number" );
    }
    return 0.0;
}

}
/**
 * @brief Evaluate a derived formula.
 * @param[in] expr [const ExprAst&] Formula expression to evaluate.
 * @param[in] resolve [const FormulaResolver&] Maps an identifier to its value; an unknown identifier is the resolver's
 * responsibility to reject.
 * @return [FormulaValue] A real value while every operand is real, else a complex value.
 */
inline FormulaValue evaluateFormula( const ExprAst& expr, const FormulaResolver& resolve ) {
    return detail::evalFormulaNode( expr, resolve );
}

/**
 * @brief Visit every identifier a formula references (function names excluded), in
 * evaluation order.
 * @param[in] e [const ExprAst&] Root of the formula expression.
 * @param[in] fn [const std::function<void( const ExprAst& )>&] Called with each identifier node.
 */
inline void forEachFormulaIdentifier( const ExprAst& e, const std::function<void( const ExprAst& )>& fn ) {
    if ( e.kind == ExprAst::Kind::Identifier ) fn( e );
    for ( const ExprAst& c : e.children ) forEachFormulaIdentifier( c, fn );
}

}

