# PHOENIX DSL kernel -- halo_to_full (halo-padded subgrids -> full grid)
#
# Op-for-op mirror of `halo_grid_to_full_grid<T>`: gathers the interior of every
# subgrid into the full grid buffer. Same indexing as halo_to_subgrid.dsl,
# direction reversed.
#
# One body, two element families: `$T` is supplied by the caller as either the
# complex list (wavefunction / reservoir) or the real list (pump / potential /
# fft mask display).

-- Input --
subgrids : $T & matrix*
-- Output --
full_grid : $T & matrix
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
