#pragma once

/**
 * @file observable_expr.hpp
 * @brief Parser and host-side evaluator for pointwise observable expressions.
 */

#include <complex>
#include <memory>
#include <string>
#include <vector>

namespace PHOENIX::Analysis {

/**
 * @brief Host-side resolution context an observable expression evaluates against.
 */
class ObservableContext {
   public:
    /**
     * @brief Destroys the context.
     */
    virtual ~ObservableContext() = default;

    /**
     * @brief True when `name` is a matrix (accessor) rather than a scalar.
     * @param[in] name [const std::string&] Identifier to classify.
     * @return [bool] True when @p name resolves to a matrix.
     */
    virtual bool isMatrix( const std::string& name ) const = 0;

    /**
     * @brief The complex element of matrix `name` at (col,row).
     * @param[in] name [const std::string&] Matrix identifier.
     * @param[in] col [int] Column index of the element.
     * @param[in] row [int] Row index of the element.
     * @return [std::complex<double>] Value of the element at (@p col, @p row).
     */
    virtual std::complex<double> matrixValue( const std::string& name, int col, int row ) const = 0;

    /**
     * @brief The real value of scalar/parameter `name` (0 when unknown).
     * @param[in] name [const std::string&] Scalar or parameter identifier.
     * @return [double] Value of @p name, or 0 when unknown.
     */
    virtual double scalarValue( const std::string& name ) const = 0;
};

/**
 * @brief A parsed, evaluable pointwise expression. Move-only (pimpl).
 */
class ObservableExpr {
   public:
    /**
     * @brief Creates an empty, invalid expression.
     */
    ObservableExpr();
    /**
     * @brief Destroys the expression and its parse tree.
     */
    ~ObservableExpr();
    /**
     * @brief Move-constructs, transferring the parse tree.
     */
    ObservableExpr( ObservableExpr&& ) noexcept;
    /**
     * @brief Move-assigns, transferring the parse tree.
     * @return [ObservableExpr&] Reference to this object.
     */
    ObservableExpr& operator=( ObservableExpr&& ) noexcept;
    /**
     * @brief Copying is disabled.
     */
    ObservableExpr( const ObservableExpr& ) = delete;
    /**
     * @brief Copy assignment is disabled.
     * @return [ObservableExpr&] Not available.
     */
    ObservableExpr& operator=( const ObservableExpr& ) = delete;

    /**
     * @brief Parses @p text and reports syntax errors through @p error.
     * @param[in] text [const std::string&] Expression source text.
     * @param[out] out [ObservableExpr&] Receives the parsed expression; reset to an empty expression first.
     * @param[out] error [std::string&] Receives the syntax-error message on failure.
     * @return [bool] false with @p error filled on a syntax error; @p out is then invalid.
     * @note Accepts `in(<matrix>)` and bare matrix or parameter names, `coord_x` /
     *       `coord_y`, `pi` / `e`, the prelude helpers, and `+ - * / ^` (right-associative).
     */
    static bool parse( const std::string& text, ObservableExpr& out, std::string& error );

    /**
     * @brief Whether the object holds a successfully parsed tree.
     * @return [bool] True when the expression parsed.
     */
    bool valid() const;

    /**
     * @brief Every referenced identifier in encounter order, for pre-resolving snapshots.
     * @return [const std::vector<std::string>&] Distinct identifiers (matrix and scalar names, coord_x, pi, ...) excluding call names.
     */
    const std::vector<std::string>& identifiers() const;

    /**
     * @brief Evaluate at (col,row) with the element's physical coordinates.
     * @param[in] ctx [const ObservableContext&] Resolver for matrix and scalar names.
     * @param[in] col [int] Column index of the element.
     * @param[in] row [int] Row index of the element.
     * @param[in] coord_x [double] Physical x coordinate bound to `coord_x`.
     * @param[in] coord_y [double] Physical y coordinate bound to `coord_y`.
     * @return [std::complex<double>] Zero for an invalid expression.
     */
    std::complex<double> eval( const ObservableContext& ctx, int col, int row,
                               double coord_x, double coord_y ) const;

   private:
    struct Impl; ///< Opaque parse tree and identifier list.
    std::unique_ptr<Impl> impl_; ///< Owned implementation.
};

}
