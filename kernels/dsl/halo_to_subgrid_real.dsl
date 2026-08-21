# PHOENIX DSL kernel -- halo_to_subgrid_real (full grid -> halo-padded
# subgrids, real field)
#
# Identical to halo_to_subgrid_complex.dsl except the element type (real
# matrices: pump / potential / fft mask display). Keep the two in sync.

-- Input --
full_grid : float64 | float32 | float16 & matrix
subgrids : float64 | float32 | float16 & matrix*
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
