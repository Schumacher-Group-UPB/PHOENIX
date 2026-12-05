#pragma once

#ifdef SFML_RENDER

/**
 * @file grid_sampling.hpp
 * @brief Grid-index to physical-coordinate conversion and nearest-neighbour downsampling shared by the panels and windows.
 */

#include <algorithm>
#include <cstddef>
#include <vector>

#include "analysis/grid_coords.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Physical coordinate of grid node @p index in the solver's node-centred convention (`x_i = -L/2 + i L/(N-1)`).
 * @param[in] index [double] Node index along the axis; fractional values interpolate.
 * @param[in] n [int] Number of nodes along the axis.
 * @param[in] length [double] Physical length L of the axis.
 * @return [double] Coordinate of the node [mum].
 */
inline double nodeCoord( double index, int n, double length ) {
    return PHOENIX::Analysis::GridAxis::of( length, n ).at( index );
}

/**
 * @brief Physical coordinate of a position inside the displayed image, where the image is the N pixels drawn around the N nodes.
 * @param[in] frac [double] Position across the image in [0, 1] (0 = first pixel edge).
 * @param[in] n [int] Number of nodes (pixels) along the axis.
 * @param[in] length [double] Physical length L of the axis.
 * @return [double] Coordinate [mum]; frac 0 and 1 are half a node step outside the first and last node.
 */
inline double imageCoord( double frac, int n, double length ) {
    return nodeCoord( frac * n - 0.5, n, length );
}

/**
 * @brief Inverse of imageCoord(): position across the displayed image of a physical coordinate.
 * @param[in] coord [double] Physical coordinate [mum].
 * @param[in] n [int] Number of nodes (pixels) along the axis.
 * @param[in] length [double] Physical length L of the axis.
 * @return [double] Fraction across the image in [0, 1] when the coordinate lies inside it.
 */
inline double imageFrac( double coord, int n, double length ) {
    const auto axis = PHOENIX::Analysis::GridAxis::of( length, n );
    return ( ( coord - axis.origin ) / axis.step + 0.5 ) / n;
}

/**
 * @brief Source index of destination cell @p dst when an axis of @p src_n cells is resampled to @p dst_n cells.
 * @param[in] dst [std::size_t] Destination index in [0, dst_n).
 * @param[in] src_n [std::size_t] Source cell count.
 * @param[in] dst_n [std::size_t] Destination cell count.
 * @return [std::size_t] Nearest source index, clamped to the valid range.
 */
inline std::size_t nearestIndex( std::size_t dst, std::size_t src_n, std::size_t dst_n ) {
    return std::min<std::size_t>( ( dst * src_n ) / dst_n, src_n - 1 );
}

/**
 * @brief Fits a grid into a square of @p max_dim cells per side, preserving the aspect ratio.
 * @param[in] src_c [std::size_t] Source column count.
 * @param[in] src_r [std::size_t] Source row count.
 * @param[in] max_dim [std::size_t] Largest allowed dimension; a grid already within it is unchanged.
 * @param[out] dst_c [int&] Destination column count, at least 1.
 * @param[out] dst_r [int&] Destination row count, at least 1.
 */
inline void fitGrid( std::size_t src_c, std::size_t src_r, std::size_t max_dim, int& dst_c, int& dst_r ) {
    dst_c = (int)src_c;
    dst_r = (int)src_r;
    const std::size_t mx = std::max( src_c, src_r );
    if ( mx > max_dim ) {
        dst_c = std::max( 1, (int)( src_c * max_dim / mx ) );
        dst_r = std::max( 1, (int)( src_r * max_dim / mx ) );
    }
}

template <typename Out, typename Src>
/**
 * @brief Nearest-neighbour resample of a row-major grid, mapping each destination cell through @p convert.
 * @tparam Out Destination element type.
 * @tparam Src Source accessor: callable as `src( row, col )`, or a pointer to row-major elements.
 * @param[in] src [const Src&] Source element accessor taking (row, col).
 * @param[in] src_c [std::size_t] Source column count.
 * @param[in] src_r [std::size_t] Source row count.
 * @param[in] dst_c [int] Destination column count.
 * @param[in] dst_r [int] Destination row count.
 * @return [std::vector<Out>] Row-major destination grid of `dst_c * dst_r` elements.
 */
std::vector<Out> downsampleNearest( const Src& src, std::size_t src_c, std::size_t src_r, int dst_c, int dst_r ) {
    std::vector<Out> out( (std::size_t)dst_c * (std::size_t)dst_r );
    for ( int r = 0; r < dst_r; ++r ) {
        const std::size_t sr = nearestIndex( (std::size_t)r, src_r, (std::size_t)dst_r );
        for ( int c = 0; c < dst_c; ++c ) {
            const std::size_t sc = nearestIndex( (std::size_t)c, src_c, (std::size_t)dst_c );
            out[(std::size_t)r * (std::size_t)dst_c + (std::size_t)c] = src( sr, sc );
        }
    }
    return out;
}

}

#endif
