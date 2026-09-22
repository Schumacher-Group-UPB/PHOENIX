#pragma once

/**
 * @file formula_eval.hpp
 * @brief Derived-formula evaluation.
 *
 * `ParameterDecl::derived_formula` is an arithmetic AST produced by the system
 * parser. This header evaluates it against an identifier resolver, so the caller
 * (SystemParameters) can supply the declared system parameters plus the
 * solver-computed base quantities without the evaluator knowing about either.
 * Host-only and backend-neutral; header-only so a host test can exercise it
 * without linking the solver.
 */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/** @brief Maps an identifier referenced by a derived formula to its numeric value. */
using FormulaResolver = std::function<double( const std::string& )>;

namespace detail {

/** @brief Apply a named arithmetic function to `args`. */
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

/** @brief Recursively evaluate one AST node. */
inline double evalFormulaNode( const ExprAst& e, const FormulaResolver& resolve ) {
    switch ( e.kind ) {
        case ExprAst::Kind::Number:
            return std::strtod( e.text.c_str(), nullptr );
        case ExprAst::Kind::Identifier:
            return resolve( e.text );
        case ExprAst::Kind::Unary: {
            if ( e.children.empty() ) throw std::runtime_error( "malformed unary" );
            const double v = evalFormulaNode( e.children[0], resolve );
            if ( e.op == "-" ) return -v;
            if ( e.op == "+" ) return v;
            throw std::runtime_error( "unsupported unary operator '" + e.op + "'" );
        }
        case ExprAst::Kind::Binary: {
            if ( e.children.size() != 2 ) throw std::runtime_error( "malformed binary" );
            const double a = evalFormulaNode( e.children[0], resolve );
            const double b = evalFormulaNode( e.children[1], resolve );
            if ( e.op == "+" ) return a + b;
            if ( e.op == "-" ) return a - b;
            if ( e.op == "*" ) return a * b;
            if ( e.op == "/" ) return a / b;
            if ( e.op == "^" ) return std::pow( a, b );
            throw std::runtime_error( "unsupported operator '" + e.op + "'" );
        }
        case ExprAst::Kind::Call: {
            std::vector<double> args;
            args.reserve( e.children.size() );
            for ( const ExprAst& c : e.children ) args.push_back( evalFormulaNode( c, resolve ) );
            return evalFormulaCall( e.text, args );
        }
        case ExprAst::Kind::Empty:
        case ExprAst::Kind::NotEmpty:
        case ExprAst::Kind::Present:
            throw std::runtime_error( "presence test is not a number" );
    }
    return 0.0;
}

} // namespace detail

/**
 * @brief Evaluate a derived formula.
 * @param expr     the parsed arithmetic AST.
 * @param resolve  maps an identifier to its numeric value; an unknown identifier
 *                 is the resolver's responsibility to reject.
 */
inline double evaluateFormula( const ExprAst& expr, const FormulaResolver& resolve ) {
    return detail::evalFormulaNode( expr, resolve );
}

} // namespace PHOENIX::System
