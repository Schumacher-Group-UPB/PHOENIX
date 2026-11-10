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
     * @brief TODO
     */
    virtual ~ObservableContext() = default;

    /**
     * @brief True when `name` is a matrix (accessor) rather than a scalar.
     * @param[in] name [const std::string&] TODO
     * @return [bool] TODO
     */
    virtual bool isMatrix( const std::string& name ) const = 0;

    /**
     * @brief The complex element of matrix `name` at (col,row).
     * @param[in] name [const std::string&] TODO
     * @param[in] col [int] TODO
     * @param[in] row [int] TODO
     * @return [std::complex<double>] TODO
     */
    virtual std::complex<double> matrixValue( const std::string& name, int col, int row ) const = 0;

    /**
     * @brief The real value of scalar/parameter `name` (0 when unknown).
     * @param[in] name [const std::string&] TODO
     * @return [double] TODO
     */
    virtual double scalarValue( const std::string& name ) const = 0;
};

/**
 * @brief A parsed, evaluable pointwise expression. Move-only (pimpl).
 */
class ObservableExpr {
   public:
    /**
     * @brief TODO
     */
    ObservableExpr();
    /**
     * @brief TODO
     */
    ~ObservableExpr();
    /**
     * @brief TODO
     */
    ObservableExpr( ObservableExpr&& ) noexcept;
    /**
     * @brief TODO
     * @return [ObservableExpr&] TODO
     */
    ObservableExpr& operator=( ObservableExpr&& ) noexcept;
    /**
     * @brief TODO
     */
    ObservableExpr( const ObservableExpr& ) = delete;
    /**
     * @brief TODO
     * @return [ObservableExpr&] TODO
     */
    ObservableExpr& operator=( const ObservableExpr& ) = delete;

    /**
     * @brief Parses @p text and reports syntax errors through @p error.
     * @param[in] text [const std::string&] TODO
     * @param[in,out] out [ObservableExpr&] TODO
     * @param[in,out] error [std::string&] TODO
     * @return [bool] false with @p error filled on a syntax error; @p out is then invalid.
     * @note Accepts `in(<matrix>)` and bare matrix or parameter names, `coord_x` /
     *       `coord_y`, `pi` / `e`, the prelude helpers, and `+ - * / ^` (right-associative).
     */
    static bool parse( const std::string& text, ObservableExpr& out, std::string& error );

    /**
     * @brief Whether the object holds a successfully parsed tree.
     * @return [bool] TODO
     */
    bool valid() const;

    /**
     * @brief Every referenced identifier in encounter order, for pre-resolving snapshots.
     * @return [const std::vector<std::string>&] TODO
     */
    const std::vector<std::string>& identifiers() const;

    /**
     * @brief Evaluate at (col,row) with the element's physical coordinates.
     * @param[in] ctx [const ObservableContext&] TODO
     * @param[in] col [int] TODO
     * @param[in] row [int] TODO
     * @param[in] coord_x [double] TODO
     * @param[in] coord_y [double] TODO
     * @return [std::complex<double>] Zero for an invalid expression.
     */
    std::complex<double> eval( const ObservableContext& ctx, int col, int row,
                               double coord_x, double coord_y ) const;

   private:
    struct Impl; ///< TODO
    std::unique_ptr<Impl> impl_; ///< TODO
};

}
