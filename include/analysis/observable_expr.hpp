#pragma once

/**
 * @file observable_expr.hpp
 * @brief A small pointwise expression evaluator for `-- Observables --` (M6.2).
 *
 * The system file authors an observable as `<reducer> <expr>` where `<expr>` is a
 * pointwise real-valued function of the system's matrices, parameters and the
 * spatial coordinates. This is that expression's parser + evaluator.
 *
 * The evaluator is HOST-side and fp64: it is driven per cadence by the
 * AnalysisEngine over a resolved matrix snapshot, exactly like the matrix-stats
 * host fallback. A device reduction would be an optimisation, not a different
 * result.
 *
 * The expression grammar mirrors the kernel-body dialect where it makes sense:
 *   - `in(<matrix>)` (and a bare `<matrix>` name) reference a matrix element;
 *   - bare parameter names resolve to their runtime value;
 *   - `coord_x` / `coord_y` are the physical coordinates of the current element;
 *   - the prelude helpers are available: cabs2, cabs/abs, abs2, real/reval,
 *     imag/imval, conj/cmi_conjugate, cmul, cadd, csub, cdiv, cmul_scalar,
 *     cadd_scalar, sqrt, exp, sin, cos, tanh, step, sign, min, max, pow;
 *   - constants `pi` / `e`; operators `+ - * /` and `^` (right-associative),
 *     unary `-`, and parentheses.
 */

#include <complex>
#include <memory>
#include <string>
#include <vector>

namespace PHOENIX::Analysis {

/**
 * @brief Resolution context an observable expression evaluates against.
 *
 * Implemented by the AnalysisEngine on top of the resolved matrix snapshots.
 */
class ObservableContext {
   public:
    virtual ~ObservableContext() = default;

    /** @brief True when `name` is a matrix (accessor) rather than a scalar. */
    virtual bool isMatrix( const std::string& name ) const = 0;

    /** @brief The complex element of matrix `name` at (col,row). */
    virtual std::complex<double> matrixValue( const std::string& name, int col, int row ) const = 0;

    /** @brief The real value of scalar/parameter `name` (0 when unknown). */
    virtual double scalarValue( const std::string& name ) const = 0;
};

/** @brief A parsed, evaluable pointwise expression. Move-only (pimpl). */
class ObservableExpr {
   public:
    ObservableExpr();
    ~ObservableExpr();
    ObservableExpr( ObservableExpr&& ) noexcept;
    ObservableExpr& operator=( ObservableExpr&& ) noexcept;
    ObservableExpr( const ObservableExpr& ) = delete;
    ObservableExpr& operator=( const ObservableExpr& ) = delete;

    /**
     * @brief Parse @p text into @p out.
     * @return false and fills @p error on a syntax error; @p out is then invalid.
     */
    static bool parse( const std::string& text, ObservableExpr& out, std::string& error );

    /** @brief True when a valid expression was parsed. */
    bool valid() const;

    /**
     * @brief Every identifier referenced (matrix or scalar), in encounter order,
     *        so the caller can pre-resolve the matrix snapshots it needs.
     */
    const std::vector<std::string>& identifiers() const;

    /** @brief Evaluate at (col,row) with the element's physical coordinates. */
    std::complex<double> eval( const ObservableContext& ctx, int col, int row,
                               double coord_x, double coord_y ) const;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace PHOENIX::Analysis
