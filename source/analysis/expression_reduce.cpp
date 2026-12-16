/**
 * @file expression_reduce.cpp
 * @brief Host-side reduction of a pointwise expression over matrix snapshots.
 */

#include "analysis/expression_reduce.hpp"
#include "analysis/grid_coords.hpp"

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

/**
 * @brief Geometry of one expression sweep: the grid shape and the grid-point spacing shared by `coord_x` / `coord_y` and the derivatives.
 */
struct Sweep {
    int            n_c = 0;  ///< Columns of the grid.
    int            n_r = 0;  ///< Rows of the grid.
    double         x0 = 0.0; ///< x coordinate of column 0, `-Lx / 2`.
    double         y0 = 0.0; ///< y coordinate of row 0, `-Ly / 2`.
    ObservableGrid grid; ///< Shape, spacing `L / (N - 1)` (the solver convention) and periodicity.
};

/**
 * @brief Derives the sweep geometry from the first slice.
 * @param[in] slices [const std::vector<std::pair<std::string, MatrixSlice>>&] Resolved slices; the first fixes the shape.
 * @param[in] Lx [double] Physical extent along x; 0 uses the column count.
 * @param[in] Ly [double] Physical extent along y; 0 uses the row count.
 * @param[in] periodic_x [bool] Whether derivatives wrap along x.
 * @param[in] periodic_y [bool] Whether derivatives wrap along y.
 * @param[out] sw [Sweep&] Receives the geometry.
 * @return [bool] False for no slice or an empty grid.
 */
bool makeSweep( const std::vector<std::pair<std::string, MatrixSlice>>& slices, double Lx, double Ly,
                bool periodic_x, bool periodic_y, Sweep& sw ) {
    if ( slices.empty() ) return false;
    sw.n_c = slices.front().second.n_c;
    sw.n_r = slices.front().second.n_r;
    if ( sw.n_c <= 0 || sw.n_r <= 0 ) return false;
    const GridAxis ax = GridAxis::of( Lx, sw.n_c );
    const GridAxis ay = GridAxis::of( Ly, sw.n_r );
    sw.x0  = ax.origin;
    sw.y0  = ay.origin;
    sw.grid.n_c        = sw.n_c;
    sw.grid.n_r        = sw.n_r;
    sw.grid.dx         = ax.step;
    sw.grid.dy         = ay.step;
    sw.grid.periodic_x = periodic_x;
    sw.grid.periodic_y = periodic_y;
    return true;
}

}

double reduceExpression( const ObservableExpr& expr,
                         const std::vector<std::pair<std::string, MatrixSlice>>& slices,
                         const std::map<std::string, double>& scalars,
                         const std::string& reducer, double Lx, double Ly, int stride,
                         bool periodic_x, bool periodic_y ) {
    Sweep sw;
    if ( !makeSweep( slices, Lx, Ly, periodic_x, periodic_y, sw ) ) return 0.0;

    stride = std::max( stride, 1 );

    SnapshotSliceCtx ctx;
    ctx.slices  = &slices;
    ctx.scalars = &scalars;

    double acc = 0.0, best = 0.0, worst = 0.0;
    bool   first = true;
    std::size_t count = 0;
    for ( int row = 0; row < sw.n_r; row += stride ) {
        const double y = sw.y0 + row * sw.grid.dy;
        for ( int col = 0; col < sw.n_c; col += stride ) {
            const double x = sw.x0 + col * sw.grid.dx;
            const std::complex<double> v = expr.eval( ctx, col, row, x, y, &sw.grid );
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

bool evaluateField( const ObservableExpr& expr,
                    const std::vector<std::pair<std::string, MatrixSlice>>& slices,
                    const std::map<std::string, double>& scalars,
                    double Lx, double Ly, bool periodic_x, bool periodic_y,
                    std::vector<double>& out, int& n_c, int& n_r ) {
    Sweep sw;
    if ( !makeSweep( slices, Lx, Ly, periodic_x, periodic_y, sw ) ) return false;

    SnapshotSliceCtx ctx;
    ctx.slices  = &slices;
    ctx.scalars = &scalars;

    n_c = sw.n_c;
    n_r = sw.n_r;
    out.resize( (std::size_t)sw.n_c * (std::size_t)sw.n_r );
    std::size_t k = 0;
    for ( int row = 0; row < sw.n_r; ++row ) {
        const double y = sw.y0 + row * sw.grid.dy;
        for ( int col = 0; col < sw.n_c; ++col )
            out[k++] = std::real( expr.eval( ctx, col, row, sw.x0 + col * sw.grid.dx, y, &sw.grid ) );
    }
    return true;
}

}
