# PHOENIX DSL kernel -- halo_sync_real (cross-subgrid halo copy, real field)
#
# Identical to halo_sync_complex.dsl except the pointer-array element type
# (real matrices: pump / potential envelopes). Keep the two in sync.

-- Input --
subgrids : float64 | float32 | float16 & matrix*
halo_map : int32 & matrix
-- Kernel --
    var halo_num = row_stride / (PHOENIX_GEOM_SUBGRIDS_COLUMNS * PHOENIX_GEOM_SUBGRIDS_ROWS);
    var sg = i / halo_num;
    var s = (i % halo_num) * 6;
    var R = sg / PHOENIX_GEOM_SUBGRIDS_COLUMNS;
    var C = sg % PHOENIX_GEOM_SUBGRIDS_COLUMNS;
    var subgrid = R * PHOENIX_GEOM_SUBGRIDS_COLUMNS + C;
    var dr = halo_map[s];
    var dc = halo_map[s + 1];
    var fr = halo_map[s + 2];
    var fc = halo_map[s + 3];
    var tr = halo_map[s + 4];
    var tc = halo_map[s + 5];
    var width = PHOENIX_GEOM_SUBGRID_N_C + 2 * PHOENIX_GEOM_SUBGRID_HALO;
    #if PHOENIX_PERIODIC_X
        const bool px = true;
    #else
        const bool px = false;
    #endif
    #if PHOENIX_PERIODIC_Y
        const bool py = true;
    #else
        const bool py = false;
    #endif
    if ((!px && (C + dc < 0 || C + dc >= PHOENIX_GEOM_SUBGRIDS_COLUMNS)) ||
        (!py && (R + dr < 0 || R + dr >= PHOENIX_GEOM_SUBGRIDS_ROWS)))
    {
        // Exact zero of the element type (self-subtraction; see the complex
        // variant's note — kept identical so the two files stay in sync).
        subgrids[subgrid][tr * width + tc] = subgrids[subgrid][tr * width + tc] - subgrids[subgrid][tr * width + tc];
    }
    else
    {
        var r_new = uint(R + dr) % uint(PHOENIX_GEOM_SUBGRIDS_ROWS);
        var c_new = uint(C + dc) % uint(PHOENIX_GEOM_SUBGRIDS_COLUMNS);
        subgrids[subgrid][tr * width + tc] = subgrids[r_new * PHOENIX_GEOM_SUBGRIDS_COLUMNS + c_new][fr * width + fc];
    }
