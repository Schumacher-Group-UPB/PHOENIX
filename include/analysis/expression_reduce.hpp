#pragma once

/**
 * @file expression_reduce.hpp
 * @brief Host-side reduction of a pointwise expression over matrix snapshots.
 */

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "analysis/matrix_source.hpp"
#include "analysis/observable_expr.hpp"

namespace PHOENIX::Analysis {

/**
 * @brief Evaluates @p expr in every cell of the grid and reduces the results.
 * This is the single evaluator behind the `-- Observables --` entries and the system's
 * `stability_omega`. A matrix named by the expression but absent from @p slices reads as zero.
 * @param[in] expr [const ObservableExpr&] Parsed expression.
 * @param[in] slices [const std::vector<std::pair<std::string, MatrixSlice>>&] Host snapshots of the matrices the
 * expression names, as (name, slice) pairs; the first slice fixes the grid shape.
 * @param[in] scalars [const std::map<std::string, double>&] Values of the scalar identifiers the expression names.
 * @param[in] reducer [const std::string&] One of `sum`, `mean`, `max`, `min`, `absmax`; `absmax` reduces the magnitude.
 * @param[in] Lx [double] Physical extent along x; 0 uses the column count as the extent.
 * @param[in] Ly [double] Physical extent along y; 0 uses the row count as the extent.
 * @param[in] stride [int] Evaluate every `stride`-th cell along both axes; 1 visits every cell, values below 1 count as 1.
 * @param[in] periodic_x [bool] True to wrap the `ddx` / `lap` neighbours along x; false clamps them at the edge.
 * @param[in] periodic_y [bool] True to wrap the `ddy` / `lap` neighbours along y; false clamps them at the edge.
 * @return [double] The reduced value; 0 for an empty grid or an unknown reducer.
 * @note `coord_x` / `coord_y` are the grid-point coordinates `-L / 2 + index * L / (N - 1)`, the solver's
 *       convention, so they are the same grid the derivative functions step over (see ObservableGrid).
 */
double reduceExpression( const ObservableExpr& expr,
                         const std::vector<std::pair<std::string, MatrixSlice>>& slices,
                         const std::map<std::string, double>& scalars,
                         const std::string& reducer, double Lx, double Ly, int stride = 1,
                         bool periodic_x = false, bool periodic_y = false );

/**
 * @brief Evaluates @p expr in every cell of the grid and keeps the field: the `field` reduction.
 * @param[in] expr [const ObservableExpr&] Parsed expression.
 * @param[in] slices [const std::vector<std::pair<std::string, MatrixSlice>>&] Host snapshots of the matrices the
 * expression names; the first slice fixes the grid shape.
 * @param[in] scalars [const std::map<std::string, double>&] Values of the scalar identifiers the expression names.
 * @param[in] Lx [double] Physical extent along x; 0 uses the column count as the extent.
 * @param[in] Ly [double] Physical extent along y; 0 uses the row count as the extent.
 * @param[in] periodic_x [bool] True to wrap the `ddx` / `lap` neighbours along x; false clamps them at the edge.
 * @param[in] periodic_y [bool] True to wrap the `ddy` / `lap` neighbours along y; false clamps them at the edge.
 * @param[out] out [std::vector<double>&] Receives the real part of the expression per cell, row-major (`row * n_c + col`); resized, capacity reused.
 * @param[out] n_c [int&] Receives the column count.
 * @param[out] n_r [int&] Receives the row count.
 * @return [bool] False for no slice or an empty grid, leaving @p out untouched.
 */
bool evaluateField( const ObservableExpr& expr,
                    const std::vector<std::pair<std::string, MatrixSlice>>& slices,
                    const std::map<std::string, double>& scalars,
                    double Lx, double Ly, bool periodic_x, bool periodic_y,
                    std::vector<double>& out, int& n_c, int& n_r );

}
