/**
 * @file expression_reduce.cpp
 * @brief Host-side reduction of a pointwise expression over matrix snapshots.
 */

#include "analysis/expression_reduce.hpp"

#include <algorithm>
#include <complex>

#include "system/definition/active_system.hpp"

namespace PHOENIX::Analysis {

namespace {

/**
 * @brief Expression context over the slices resolved for one expression.
 * The accessors walk a small slice vector rather than a name-keyed map: the
 * evaluator calls matrixValue() per cell, so a map lookup would add a string
 * compare to the inner loop.
 */
struct SnapshotSliceCtx final : public ObservableContext {
    const std::vector<std::pair<std::string, MatrixSlice>>* slices  = nullptr; ///< Slices resolved for the expression, as (name, slice) pairs.
    const std::map<std::string, double>*                    scalars = nullptr; ///< Scalar values resolved for the expression, by name.

    /**
     * @brief Tells whether an identifier names a matrix.
     * @param[in] n [const std::string&] Identifier from the expression.
     * @return [bool] True when a resolved slice carries the name or the active system declares such a matrix.
     */
    bool isMatrix( const std::string& n ) const override {
        for ( const auto& s : *slices )
            if ( s.first == n ) return true;
        return PHOENIX::System::activeDocument().findMatrix( n ) >= 0;
    }
    /**
     * @brief Reads one cell of a resolved slice.
     * @param[in] n [const std::string&] Matrix name.
     * @param[in] c [int] Column index.
     * @param[in] r [int] Row index.
     * @return [std::complex<double>] The cell value, or zero for an unknown matrix or an out-of-range cell.
     */
    std::complex<double> matrixValue( const std::string& n, int c, int r ) const override {
        for ( const auto& s : *slices ) {
            if ( s.first != n ) continue;
            const MatrixSlice& m = s.second;
            if ( c < 0 || r < 0 || c >= m.n_c || r >= m.n_r ) return {};
            const std::size_t idx = (std::size_t)r * (std::size_t)m.n_c + (std::size_t)c;
            if ( idx >= m.n ) return {};
            return m.is_complex ? std::complex<double>( m.cdata[idx] )
                                : std::complex<double>( (double)m.rdata[idx], 0.0 );
        }
        return {};
    }
    /**
     * @brief Reads one resolved scalar.
     * @param[in] n [const std::string&] Scalar name.
     * @return [double] The scalar value, or zero when it was not resolved.
     */
    double scalarValue( const std::string& n ) const override {
        auto it = scalars->find( n );
        return it == scalars->end() ? 0.0 : it->second;
    }
};

}

double reduceExpression( const ObservableExpr& expr,
                         const std::vector<std::pair<std::string, MatrixSlice>>& slices,
                         const std::map<std::string, double>& scalars,
                         const std::string& reducer, double Lx, double Ly, int stride ) {
    if ( slices.empty() ) return 0.0;
    const int N_c = slices.front().second.n_c;
    const int N_r = slices.front().second.n_r;
    if ( N_c <= 0 || N_r <= 0 ) return 0.0;
    const double dx = ( Lx > 0.0 ? Lx : (double)N_c ) / N_c;
    const double dy = ( Ly > 0.0 ? Ly : (double)N_r ) / N_r;

    stride = std::max( stride, 1 );

    SnapshotSliceCtx ctx;
    ctx.slices  = &slices;
    ctx.scalars = &scalars;

    double acc = 0.0, best = 0.0, worst = 0.0;
    bool   first = true;
    std::size_t count = 0;
    for ( int row = 0; row < N_r; row += stride ) {
        const double y = -Ly / 2.0 + ( row + 0.5 ) * dy;
        for ( int col = 0; col < N_c; col += stride ) {
            const double x = -Lx / 2.0 + ( col + 0.5 ) * dx;
            const std::complex<double> v = expr.eval( ctx, col, row, x, y );
            double rv = std::real( v );
            if ( reducer == "absmax" ) rv = std::abs( v );
            if ( first ) { best = worst = rv; first = false; }
            else { best = std::max( best, rv ); worst = std::min( worst, rv ); }
            acc += rv;
            ++count;
        }
    }
    if ( reducer == "sum" )  return acc;
    if ( reducer == "mean" ) return count ? acc / (double)count : 0.0;
    if ( reducer == "max" || reducer == "absmax" ) return best;
    if ( reducer == "min" )  return worst;
    return 0.0;
}

}
