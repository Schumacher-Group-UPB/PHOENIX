#pragma once

/**
 * @file subgrid_geometry.hpp
 * @brief Single source of truth for the subgrid geometry math.
 *
 *   - deriveSubgridGeometry: fill the derived subgrid dimensions from the grid,
 *     the chosen subgrid layout and the halo.
 *   - buildHaloMap: the cross-subgrid halo copy map (4 ints per span:
 *     dir, src_off, dst_off, len), one launch-domain entry per (subgrid, ring).
 *
 * Both are used by Solver::initialize AND the autotuner, which sweeps candidate
 * subgrid layouts and must re-derive geometry + rebuild the halo map per
 * candidate to time the halo-sync kernel representatively.
 *
 *   - buildHaloCopies: the SPAN list expanded into one entry per copied
 *     ELEMENT. This is what the halo_sync kernel consumes; the span form stays
 *     the readable/host-testable description of the exchange.
 *
 * Host-compiler-safe (no CUDA API); nvcc and host TUs may both include it.
 */

#include <string>
#include <vector>

#include "core/types.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {

/**
 * @brief Human-readable error for an invalid subgrid layout (empty = valid).
 *
 * Shared by the CLI (calculateAuto throws) and the GUI validator so the two can
 * never disagree. `N_c`/`N_r` must be positive and exactly divisible by the
 * layout — deriveSubgridGeometry integer-divides, so a remainder silently drops
 * whole rows/columns.
 *
 * @param p  the kernel parameters carrying the grid and subgrid layout.
 * @return   an error message, or the empty string when the layout is valid.
 */
inline std::string subgridLayoutError( const SystemParameters::KernelParameters& p ) {
    if ( p.N_c == 0 || p.N_r == 0 )
        return ""; // grid not known yet (the --help path calls calculateAuto early)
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
 * @param p  the kernel parameters; its derived `subgrid_*` fields are written.
 */
inline void deriveSubgridGeometry( SystemParameters::KernelParameters& p ) {
    p.subgrid_N_c = p.N_c / p.subgrids_columns;
    p.subgrid_N_r = p.N_r / p.subgrids_rows;
    p.subgrid_N2 = p.subgrid_N_c * p.subgrid_N_r;
    p.subgrid_N2_with_halo = ( p.subgrid_N_c + 2 * p.halo_size ) * ( p.subgrid_N_r + 2 * p.halo_size );
    p.subgrid_row_offset = p.subgrid_N_c + 2 * p.halo_size;
}

/**
 * @brief The halo map for a subgrid geometry, as row SPANS.
 *
 * Each entry copies one contiguous run of `len` elements: 4 ints
 * `{dir, src_off, dst_off, len}` where `dir = (dr+1)*3 + (dc+1)` identifies the
 * neighbour and the offsets are in the padded subgrid's linear space. A span is
 * one row of an edge/corner band, so every copy is contiguous in both source and
 * destination. The map is shared by all subgrids; the source subgrid is resolved
 * at run time from (R, C, dr, dc).
 *
 * @param subgrid_N_r  rows per subgrid.
 * @param subgrid_N_c  columns per subgrid.
 * @param halo_size    halo rings per subgrid.
 * @return             the flattened span list.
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
                halo_map.push_back( int( ( fr0 + i ) * width + fc0 ) ); // src_off
                halo_map.push_back( int( ( tr0 + i ) * width + tc0 ) ); // dst_off
                halo_map.push_back( len );
            }
        }
    }
    return halo_map;
}

/** @brief Ints per halo-map entry (span form); single source for the kernel
 *         emission, the launch geometry and the test reference. */
inline constexpr int kHaloMapStride = 4;

/**
 * @brief Exact number of span entries a shared halo map holds for this geometry.
 *
 * Derived from buildHaloMap: 2*N_r row-spans for the left/right bands plus
 * 6*halo for the top/bottom bands and the four corners.
 *
 * @param subgrid_N_r  rows per subgrid.
 * @param halo_size    halo rings per subgrid.
 * @return             the span count.
 */
inline Type::uint32 haloMapSpanCount( Type::uint32 subgrid_N_r, Type::uint32 halo_size ) {
    return 2 * subgrid_N_r + 6 * halo_size;
}

/** @brief Ints per halo copy entry (element form); the device-side sibling of
 *         kHaloMapStride. */
inline constexpr int kHaloCopyStride = 4;

/**
 * @brief Elements ONE subgrid's halo exchange copies (the sum of the span lens).
 * @param spans  a flattened span list, as returned by buildHaloMap.
 * @return       the element count.
 */
inline Type::uint32 haloMapElementCount( const std::vector<int>& spans ) {
    Type::uint32 n = 0;
    for ( std::size_t s = 0; s + kHaloMapStride <= spans.size(); s += kHaloMapStride )
        if ( spans[s + 3] > 0 ) n += Type::uint32( spans[s + 3] );
    return n;
}

/**
 * @brief Copy-list entry count for a geometry and layout (all subgrids).
 * @param subgrid_N_r  rows per subgrid.
 * @param subgrid_N_c  columns per subgrid.
 * @param halo_size    halo rings per subgrid.
 * @param subgrids_columns  subgrid layout columns.
 * @param subgrids_rows     subgrid layout rows.
 * @return             entries in the buffer halo_map must hold (times kHaloCopyStride).
 */
inline Type::uint32 haloCopyCount( Type::uint32 subgrid_N_r, Type::uint32 subgrid_N_c, Type::uint32 halo_size,
                                   Type::uint32 subgrids_columns, Type::uint32 subgrids_rows ) {
    const Type::uint32 layout = ( subgrids_columns ? subgrids_columns : 1 ) * ( subgrids_rows ? subgrids_rows : 1 );
    return haloMapElementCount( buildHaloMap( subgrid_N_r, subgrid_N_c, halo_size ) ) * layout;
}

/**
 * @brief The halo map expanded into ONE ENTRY PER COPIED ELEMENT.
 *
 * The span form (buildHaloMap) describes the exchange the way a human reasons
 * about it: one contiguous run per padded row of an edge/corner band, shared by
 * all subgrids. That shape forces the device kernel into "one thread per SPAN,
 * loop over the run", which leaves the GPU almost entirely idle — a halo of a
 * 512^2 subgrid is ~1k spans for ~8k elements, i.e. 1k threads on 48 SMs, each
 * running a serial copy loop.
 *
 * This expansion keeps the exact same semantics but stores one entry per
 * element, so the kernel becomes "one thread per element" with no loop:
 *
 *   entry = { dir, src_off, dst_off, sg }
 *
 * with `dir = (dr+1)*3 + (dc+1)` as in the span form, the offsets already
 * advanced by the element's index within its span, and `sg` the TARGET subgrid
 * (the map is shared, so the same span list is replicated for every subgrid).
 * The kernel still resolves the source subgrid from (sg, dir) and still applies
 * the wall/absorber rules itself — the boundary semantics stay in one place
 * (kernels/dsl/halo_sync.dsl).
 *
 * @param subgrid_N_r  rows per subgrid.
 * @param subgrid_N_c  columns per subgrid.
 * @param halo_size    halo rings per subgrid.
 * @param subgrids_columns  subgrid layout columns.
 * @param subgrids_rows     subgrid layout rows.
 * @return             the flattened copy list.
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

} // namespace PHOENIX
