#pragma once

/**
 * @file subgrid_geometry.hpp
 * @brief Single source of truth for the subgrid geometry math.
 *
 * Derives the subgrid dimensions, builds the row-span halo map, and expands it
 * into one entry per copied element. Host-compiler-safe: no CUDA API.
 */

#include <string>
#include <vector>

#include "core/types.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {

/**
 * @brief Human-readable error for an invalid subgrid layout (empty = valid).
 *
 * Shared by the CLI and the GUI validator so the two cannot disagree.
 * @param[in] p [const SystemParameters::KernelParameters&] The kernel parameters carrying the grid and subgrid layout.
 * @return [std::string] An error message, or the empty string when the layout is valid.
 * @note `N_c`/`N_r` must be positive and exactly divisible by the layout, since deriveSubgridGeometry
 * integer-divides and a remainder would silently drop whole rows or columns. Returns empty when
 * the grid is not known yet.
 */
inline std::string subgridLayoutError( const SystemParameters::KernelParameters& p ) {
    if ( p.N_c == 0 || p.N_r == 0 )
        return "";
    if ( p.subgrids_columns == 0 || p.subgrids_rows == 0 )
        return "subgrid layout must have at least one subgrid per axis";
    if ( p.N_c % p.subgrids_columns != 0 )
        return "--solver subgrid columns (" + std::to_string( p.subgrids_columns ) +
               ") must divide N_c (" + std::to_string( p.N_c ) + ").";
    if ( p.N_r % p.subgrids_rows != 0 )
        return "--solver subgrid rows (" + std::to_string( p.subgrids_rows ) +
               ") must divide N_r (" + std::to_string( p.N_r ) + ").";
    if ( p.N_c / p.subgrids_columns == 0 || p.N_r / p.subgrids_rows == 0 )
        return "subgrid layout leaves an empty subgrid";
    return "";
}

/**
 * @brief Fill the derived subgrid dimensions from the grid, layout and halo.
 * @param[in,out] p [SystemParameters::KernelParameters&] The kernel parameters; its derived `subgrid_*` fields are written.
 */
inline void deriveSubgridGeometry( SystemParameters::KernelParameters& p ) {
    p.subgrid_N_c = p.N_c / p.subgrids_columns;
    p.subgrid_N_r = p.N_r / p.subgrids_rows;
    p.subgrid_N2 = p.subgrid_N_c * p.subgrid_N_r;
    p.subgrid_N2_with_halo = ( p.subgrid_N_c + 2 * p.halo_size ) * ( p.subgrid_N_r + 2 * p.halo_size );
    p.subgrid_row_offset = p.subgrid_N_c + 2 * p.halo_size;
}

/**
 * @brief The halo map for a subgrid geometry, as row spans.
 * An entry is 4 ints {dir, src_off, dst_off, len}: one padded row of an edge or corner band, so
 * every copy is contiguous in source and destination. dir = (dr+1)*3 + (dc+1) identifies the
 * neighbour and the offsets are in the padded subgrid's linear space. The map is shared by all
 * subgrids; the source subgrid is resolved at run time from (R, C, dr, dc).
 * @param[in] subgrid_N_r [Type::uint32] Rows per subgrid.
 * @param[in] subgrid_N_c [Type::uint32] Columns per subgrid.
 * @param[in] halo_size [Type::uint32] Halo rings per subgrid.
 * @return [std::vector<int>] The flattened span list.
 */
inline std::vector<int> buildHaloMap( Type::uint32 subgrid_N_r, Type::uint32 subgrid_N_c, Type::uint32 halo_size ) {
    auto delta = []( int a, int b ) { return a == b ? 1 : 0; };

    const int width = int( subgrid_N_c ) + 2 * int( halo_size );
    std::vector<int> halo_map;
    for ( int dr = -1; dr <= 1; dr++ ) {
        for ( int dc = -1; dc <= 1; dc++ ) {
            if ( dc == 0 and dr == 0 )
                continue;

            const Type::uint32 fr0 = delta( -1, dr ) * subgrid_N_r + ( 1 - delta( -1, dr ) ) * halo_size;
            const Type::uint32 fr1 = ( delta( 0, dr ) + delta( -1, dr ) ) * subgrid_N_r + halo_size + delta( dr, 1 ) * halo_size;
            const Type::uint32 fc0 = delta( -1, dc ) * subgrid_N_c + ( 1 - delta( -1, dc ) ) * halo_size;
            const Type::uint32 fc1 = ( delta( 0, dc ) + delta( -1, dc ) ) * subgrid_N_c + halo_size + delta( dc, 1 ) * halo_size;

            const Type::uint32 tr0 = delta( 1, dr ) * subgrid_N_r + ( 1 - delta( -1, dr ) ) * halo_size;
            const Type::uint32 tc0 = delta( 1, dc ) * subgrid_N_c + ( 1 - delta( -1, dc ) ) * halo_size;

            const int dir = ( dr + 1 ) * 3 + ( dc + 1 );
            const int len = int( fc1 - fc0 );
            const int rows = int( fr1 - fr0 );

            for ( int i = 0; i < rows; i++ ) {
                halo_map.push_back( dir );
                halo_map.push_back( int( ( fr0 + i ) * width + fc0 ) );
                halo_map.push_back( int( ( tr0 + i ) * width + tc0 ) );
                halo_map.push_back( len );
            }
        }
    }
    return halo_map;
}

inline constexpr int kHaloMapStride = 4; ///< Ints per halo-map entry (span form); shared by the kernel emission, the launch geometry and the tests.

/**
 * @brief Exact number of span entries a shared halo map holds for this geometry.
 * @param[in] subgrid_N_r [Type::uint32] Rows per subgrid.
 * @param[in] halo_size [Type::uint32] Halo rings per subgrid.
 * @return [Type::uint32] The span count: 2*N_r for the left/right bands, plus 6*halo for the top/bottom bands
 * and the four corners.
 */
inline Type::uint32 haloMapSpanCount( Type::uint32 subgrid_N_r, Type::uint32 halo_size ) {
    return 2 * subgrid_N_r + 6 * halo_size;
}

inline constexpr int kHaloCopyStride = 4; ///< Ints per halo copy entry (element form); the device-side sibling of kHaloMapStride.

/**
 * @brief The number of elements one subgrid's halo exchange copies (the sum of the span lens).
 * @param[in] spans [const std::vector<int>&] A flattened span list, as returned by buildHaloMap.
 * @return [Type::uint32] The element count.
 */
inline Type::uint32 haloMapElementCount( const std::vector<int>& spans ) {
    Type::uint32 n = 0;
    for ( std::size_t s = 0; s + kHaloMapStride <= spans.size(); s += kHaloMapStride )
        if ( spans[s + 3] > 0 ) n += Type::uint32( spans[s + 3] );
    return n;
}

/**
 * @brief Copy-list entry count for a geometry and layout (all subgrids).
 * @param[in] subgrid_N_r [Type::uint32] Rows per subgrid.
 * @param[in] subgrid_N_c [Type::uint32] Columns per subgrid.
 * @param[in] halo_size [Type::uint32] Halo rings per subgrid.
 * @param[in] subgrids_columns [Type::uint32] Subgrid layout columns.
 * @param[in] subgrids_rows [Type::uint32] Subgrid layout rows.
 * @return [Type::uint32] Entries in the buffer halo_map must hold (times kHaloCopyStride).
 */
inline Type::uint32 haloCopyCount( Type::uint32 subgrid_N_r, Type::uint32 subgrid_N_c, Type::uint32 halo_size,
                                   Type::uint32 subgrids_columns, Type::uint32 subgrids_rows ) {
    const Type::uint32 layout = ( subgrids_columns ? subgrids_columns : 1 ) * ( subgrids_rows ? subgrids_rows : 1 );
    return haloMapElementCount( buildHaloMap( subgrid_N_r, subgrid_N_c, halo_size ) ) * layout;
}

/**
 * @brief The halo map expanded into one entry per copied element.
 * The span form would force the kernel into one thread per span looping over the run, leaving the
 * GPU mostly idle on a large subgrid. Each entry is {dir, src_off, dst_off, sg}, with the offsets
 * already advanced by the element's index in its span and `sg` the target subgrid, so the kernel
 * runs one thread per element with no loop and keeps the boundary rules in one place.
 * @param[in] subgrid_N_r [Type::uint32] Rows per subgrid.
 * @param[in] subgrid_N_c [Type::uint32] Columns per subgrid.
 * @param[in] halo_size [Type::uint32] Halo rings per subgrid.
 * @param[in] subgrids_columns [Type::uint32] Subgrid layout columns.
 * @param[in] subgrids_rows [Type::uint32] Subgrid layout rows.
 * @return [std::vector<int>] The flattened copy list.
 */
inline std::vector<int> buildHaloCopies( Type::uint32 subgrid_N_r, Type::uint32 subgrid_N_c, Type::uint32 halo_size,
                                         Type::uint32 subgrids_columns, Type::uint32 subgrids_rows ) {
    const std::vector<int> spans = buildHaloMap( subgrid_N_r, subgrid_N_c, halo_size );
    const Type::uint32 layout = ( subgrids_columns ? subgrids_columns : 1 ) * ( subgrids_rows ? subgrids_rows : 1 );

    std::vector<int> copies;
    copies.reserve( size_t( haloMapElementCount( spans ) ) * layout * kHaloCopyStride );
    for ( Type::uint32 sg = 0; sg < layout; ++sg ) {
        for ( std::size_t s = 0; s + kHaloMapStride <= spans.size(); s += kHaloMapStride ) {
            const int dir = spans[s];
            const int src0 = spans[s + 1];
            const int dst0 = spans[s + 2];
            const int len = spans[s + 3];
            for ( int k = 0; k < len; ++k ) {
                copies.push_back( dir );
                copies.push_back( src0 + k );
                copies.push_back( dst0 + k );
                copies.push_back( int( sg ) );
            }
        }
    }
    return copies;
}

}
