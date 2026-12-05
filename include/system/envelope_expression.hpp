#pragma once

/**
 * @file envelope_expression.hpp
 * @brief Spatial profile given as a formula in the grid coordinates, for `expr` envelope terms.
 */

#include <complex>
#include <string>

#include "analysis/observable_expr.hpp"

namespace PHOENIX {

/**
 * @brief A parsed formula `f(x, y)` evaluated on the host at physical grid coordinates.
 *
 * The formula uses the observable-expression grammar (`+ - * / ^`, `exp`, `sin`, `cos`, `sqrt`,
 * `tanh`, `abs`, `step`, `atan2`, `arg`, ...). The variables are `x` and `y` (also `coord_x` and
 * `coord_y`), `r = sqrt(x^2 + y^2)` and `phi = atan2(y, x)`, all in mum and measured from the grid
 * centre, plus the constants `pi` and `e`. Matrix names, parameters and derivatives are not available.
 */
class EnvelopeExpression {
   public:
    /**
     * @brief Creates an empty expression that evaluates to zero.
     */
    EnvelopeExpression() = default;

    /**
     * @brief Parses @p text and checks that it only references the available variables.
     * @param[in] text [const std::string&] Formula source.
     * @param[out] out [EnvelopeExpression&] Receives the parsed formula on success.
     * @param[out] error [std::string&] Receives a human-readable message on failure.
     * @return [bool] true when @p text is a valid formula in x and y.
     */
    static bool compile( const std::string& text, EnvelopeExpression& out, std::string& error );

    /**
     * @brief Evaluates the formula at one point.
     * @param[in] x [double] Physical x coordinate [mum].
     * @param[in] y [double] Physical y coordinate [mum].
     * @return [std::complex<double>] The formula value; zero for an empty expression.
     */
    std::complex<double> evaluate( double x, double y ) const;

    /**
     * @brief The variable names a formula may use.
     * @return [const char*] Comma-separated list, for messages and help text.
     */
    static const char* variableList();

   private:
    Analysis::ObservableExpr expr_; ///< Parsed tree.
};

}
