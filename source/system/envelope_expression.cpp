/**
 * @file envelope_expression.cpp
 * @brief Compilation and host evaluation of `expr` envelope formulas.
 */

#include "system/envelope_expression.hpp"

#include <algorithm>
#include <cmath>

namespace {

/**
 * @brief Resolver that binds the coordinate variables of one evaluation point.
 */
class CoordinateContext final : public PHOENIX::Analysis::ObservableContext {
   public:
    /**
     * @brief Binds the point the variables resolve to.
     * @param[in] x [double] Physical x coordinate [mum].
     * @param[in] y [double] Physical y coordinate [mum].
     */
    CoordinateContext( double x, double y ) : x_( x ), y_( y ) {}

    /**
     * @brief No matrix is addressable from an envelope formula.
     * @param[in] name [const std::string&] Identifier; unused.
     * @return [bool] Always false.
     */
    bool isMatrix( const std::string& ) const override { return false; }

    /**
     * @brief Matrices do not exist here.
     * @return [std::complex<double>] Always zero.
     */
    std::complex<double> matrixValue( const std::string&, int, int ) const override { return { 0.0, 0.0 }; }

    /**
     * @brief Resolves `x`, `y`, `r` and `phi`.
     * @param[in] name [const std::string&] Variable name.
     * @return [double] The variable value, or zero for any other name.
     */
    double scalarValue( const std::string& name ) const override {
        if ( name == "x" ) return x_;
        if ( name == "y" ) return y_;
        if ( name == "r" ) return std::hypot( x_, y_ );
        if ( name == "phi" ) return std::atan2( y_, x_ );
        return 0.0;
    }

   private:
    double x_; ///< Physical x coordinate.
    double y_; ///< Physical y coordinate.
};

}

bool PHOENIX::EnvelopeExpression::compile( const std::string& text, EnvelopeExpression& out, std::string& error ) {
    Analysis::ObservableExpr parsed;
    if ( !Analysis::ObservableExpr::parse( text, parsed, error ) )
        return false;
    static const char* const kAllowed[] = { "x", "y", "r", "phi", "coord_x", "coord_y", "pi", "e" };
    for ( const std::string& id : parsed.identifiers() ) {
        if ( std::find( std::begin( kAllowed ), std::end( kAllowed ), id ) == std::end( kAllowed ) ) {
            error = "unknown variable '" + id + "' (available: " + variableList() + ")";
            return false;
        }
    }
    out.expr_ = std::move( parsed );
    return true;
}

std::complex<double> PHOENIX::EnvelopeExpression::evaluate( double x, double y ) const {
    if ( !expr_.valid() ) return { 0.0, 0.0 };
    const CoordinateContext ctx( x, y );
    return expr_.eval( ctx, 0, 0, x, y );
}

const char* PHOENIX::EnvelopeExpression::variableList() {
    return "x, y, r, phi, coord_x, coord_y, pi, e";
}
