# PHOENIX DSL kernel -- halo_to_full_complex (halo-padded subgrids -> full
# grid)
#
# Op-for-op mirror of `halo_grid_to_full_grid<T>` (subplan 16): gathers the
# interior of every subgrid into the full grid buffer. Same indexing as
# halo_to_subgrid_complex.dsl, direction reversed.

-- Input --
subgrids : complex64 | complex32 & matrix*
-- Output --
full_grid : complex64 | complex32 & matrix
-- Kernel --
    var r = i / row_stride;
    var c = i % row_stride;
    var R = r / PHOENIX_GEOM_SUBGRID_N_R;
    var C = c / PHOENIX_GEOM_SUBGRID_N_C;
    var sg = R * PHOENIX_GEOM_SUBGRIDS_COLUMNS + C;
    var rs = PHOENIX_GEOM_SUBGRID_HALO + r % PHOENIX_GEOM_SUBGRID_N_R;
    var cs = PHOENIX_GEOM_SUBGRID_HALO + c % PHOENIX_GEOM_SUBGRID_N_C;
    var width = PHOENIX_GEOM_SUBGRID_N_C + 2 * PHOENIX_GEOM_SUBGRID_HALO;
    full_grid[i] = subgrids[sg][rs * width + cs];
