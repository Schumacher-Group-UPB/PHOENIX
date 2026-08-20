# PHOENIX DSL kernel -- halo_to_subgrid_complex (full grid -> halo-padded
# subgrids)
#
# Op-for-op mirror of `full_grid_to_halo_grid<T>` (subplan 16): scatters the
# full grid buffer into the interior of every subgrid (halos stay untouched —
# the caller synchronizes them separately). Full-grid skeleton (geometry
# {N_c, N_r, 0, 0, N_c}); `row_stride` is the full width. The subgrid interior
# cell is `halo + (row/col) % subgrid_dim`.

-- Input --
full_grid : complex64 | complex32 & matrix
subgrids : complex64 | complex32 & matrix*
-- Kernel --
    var r = i / row_stride;
    var c = i % row_stride;
    var R = r / PHOENIX_GEOM_SUBGRID_N_R;
    var C = c / PHOENIX_GEOM_SUBGRID_N_C;
    var sg = R * PHOENIX_GEOM_SUBGRIDS_COLUMNS + C;
    var rs = PHOENIX_GEOM_SUBGRID_HALO + r % PHOENIX_GEOM_SUBGRID_N_R;
    var cs = PHOENIX_GEOM_SUBGRID_HALO + c % PHOENIX_GEOM_SUBGRID_N_C;
    var width = PHOENIX_GEOM_SUBGRID_N_C + 2 * PHOENIX_GEOM_SUBGRID_HALO;
    subgrids[sg][rs * width + cs] = full_grid[i];
