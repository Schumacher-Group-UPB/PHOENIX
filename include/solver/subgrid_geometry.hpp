#pragma once

// Single source of truth for the subgrid geometry math that used to live
// inline in Solver::initialize (solver_initialization.cu):
//   - deriveSubgridGeometry: fill the derived subgrid dimensions from the
//     grid + chosen subgrid layout + halo.
//   - buildHaloMap: the cross-subgrid halo copy map (6 ints per halo cell:
//     dr, dc, from_row, from_col, to_row, to_col), one launch-domain entry per
//     (subgrid, ring).
// Both are used by Solver::initialize AND the autotuner (subplan 19), which
// sweeps candidate subgrid layouts and must re-derive geometry + rebuild the
// halo map per candidate to time the halo-sync kernel representatively.
//
// Host-compiler-safe (no CUDA API); nvcc and host TUs may both include it.

#include <vector>

#include "cuda/typedef.cuh"
#include "system/system_parameters.hpp"

namespace PHOENIX {

inline void deriveSubgridGeometry( SystemParameters::KernelParameters& p ) {
    p.subgrid_N_c = p.N_c / p.subgrids_columns;
    p.subgrid_N_r = p.N_r / p.subgrids_rows;
    p.subgrid_N2 = p.subgrid_N_c * p.subgrid_N_r;
    p.subgrid_N2_with_halo = ( p.subgrid_N_c + 2 * p.halo_size ) * ( p.subgrid_N_r + 2 * p.halo_size );
    p.subgrid_row_offset = p.subgrid_N_c + 2 * p.halo_size;
}

// The halo map for a subgrid geometry. Row/col maths preserved verbatim from
// the retired inline version in Solver::initializeHaloMap.
inline std::vector<int> buildHaloMap( Type::uint32 subgrid_N_r, Type::uint32 subgrid_N_c, Type::uint32 halo_size ) {
    auto delta = []( int a, int b ) { return a == b ? 1 : 0; };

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
            const Type::uint32 tr1 = ( 1 - delta( -1, dr ) ) * subgrid_N_r + halo_size + delta( 1, dr ) * halo_size;
            const Type::uint32 tc0 = delta( 1, dc ) * subgrid_N_c + ( 1 - delta( -1, dc ) ) * halo_size;
            const Type::uint32 tc1 = ( 1 - delta( -1, dc ) ) * subgrid_N_c + halo_size + delta( 1, dc ) * halo_size;

            for ( int i = 0; i < int( fr1 - fr0 ); i++ ) {
                for ( int j = 0; j < int( fc1 - fc0 ); j++ ) {
                    const int from_row = fr0 + i;
                    const int from_col = fc0 + j;
                    const int to_row = tr0 + i;
                    const int to_col = tc0 + j;
                    halo_map.push_back( dr );
                    halo_map.push_back( dc );
                    halo_map.push_back( from_row );
                    halo_map.push_back( from_col );
                    halo_map.push_back( to_row );
                    halo_map.push_back( to_col );
                }
            }
        }
    }
    return halo_map;
}

} // namespace PHOENIX
