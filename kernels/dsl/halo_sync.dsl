# PHOENIX DSL kernel -- halo_sync (cross-subgrid halo copy)
#
# One thread per (subgrid, halo-map span): the map stores contiguous row spans
# `{dir, src_off, dst_off, len}` in the padded subgrid's linear space. `dir`
# encodes the neighbour as (dr+1)*3 + (dc+1); the source subgrid is resolved at
# run time from the target's (R, C) and that direction (or zeroed when the span
# crosses a non-periodic boundary). Copying a whole run keeps the loads/stores
# contiguous, so the compiler can vectorize them.
#
# One body, two element families: `$T` is supplied by the caller as either the
# complex list (wavefunction / reservoir / pulse) or the real list (pump /
# potential envelopes). The body is element-type agnostic — it only copies.
#
# The pointer array (`& matrix*`) binds the device array of per-subgrid base
# pointers (T**), so one launch can reach every subgrid. The periodic wrap uses
# unsigned modulo on purpose: (R+dr) with dr = -1 becomes 0xFFFFFFFF, then
# % rows wraps, which signed arithmetic would not.
#
# Whole-grid skeleton (geometry {span_num * subgrids, 1, 0, 0, ...}); the
# cross-subgrid geometry (subgrid dims, layout, periodic flags) is baked.

-- Input --
subgrids : $T & matrix*
halo_map : int32 & matrix
-- Kernel --
    var span_num = row_stride / (PHOENIX_GEOM_SUBGRIDS_COLUMNS * PHOENIX_GEOM_SUBGRIDS_ROWS);
    var sg = i / span_num;
    var s = (i % span_num) * 4;
    var R = sg / PHOENIX_GEOM_SUBGRIDS_COLUMNS;
    var C = sg % PHOENIX_GEOM_SUBGRIDS_COLUMNS;
    var subgrid = R * PHOENIX_GEOM_SUBGRIDS_COLUMNS + C;
    var dir = halo_map[s];
    var src_off = halo_map[s + 1];
    var dst_off = halo_map[s + 2];
    var len = halo_map[s + 3];
    var dr = dir / 3 - 1;
    var dc = dir % 3 - 1;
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
    // Absorber: the ghost is (1 - coefficient) times the adjacent interior
    // value. `PHOENIX_ABSORBER_*_PCT` is the coefficient in permille (integer so
    // it can drive #if); `PHOENIX_ABSORBER_*` / `PHOENIX_ONE_*` are the same
    // values spelled in the element's own scalar type (0.5f vs 0.5), because the
    // generic complex operators only match an exactly-typed scalar.
    #if PHOENIX_ABSORBER_X_PCT > 0 || PHOENIX_ABSORBER_Y_PCT > 0
        // Geometry needed to find the cell ADJACENT to a boundary span (the halo
        // map's `src_off` points at the periodic wrap source, which is the wrong
        // side for a non-periodic wall).
        var width = PHOENIX_GEOM_SUBGRID_N_C + 2 * PHOENIX_GEOM_SUBGRID_HALO;
        var dst_row = dst_off / width;
        var dst_col = dst_off % width;
    #endif
    if (!px && (C + dc < 0 || C + dc >= PHOENIX_GEOM_SUBGRIDS_COLUMNS))
    {
        #if PHOENIX_ABSORBER_X_PCT > 0
            var keep_x = PHOENIX_ONE_X - PHOENIX_ABSORBER_X;
            // Nearest interior row/column, i.e. the boundary-adjacent cell. The
            // ghost is a constant (1-coefficient) extension of it (a Robin /
            // impedance wall), held fixed for the whole step.
            var row_t = dr < 0 ? PHOENIX_GEOM_SUBGRID_HALO
                       : (dr > 0 ? PHOENIX_GEOM_SUBGRID_N_R + PHOENIX_GEOM_SUBGRID_HALO - 1 : dst_row);
            var col_t = dc < 0 ? PHOENIX_GEOM_SUBGRID_HALO : PHOENIX_GEOM_SUBGRID_N_C + PHOENIX_GEOM_SUBGRID_HALO - 1;
            var src_idx = row_t * width + col_t;
            for (int k = 0; k < len; k++)
                subgrids[subgrid][dst_off + k] = subgrids[subgrid][src_idx] * keep_x;
        #else
            // Exact zero of the element type (self-subtraction, the codebase's
            // established pattern — `= 0` does not convert to complex in Slang).
            for (int k = 0; k < len; k++)
                subgrids[subgrid][dst_off + k] = subgrids[subgrid][dst_off + k] - subgrids[subgrid][dst_off + k];
        #endif
    }
    else if (!py && (R + dr < 0 || R + dr >= PHOENIX_GEOM_SUBGRIDS_ROWS))
    {
        #if PHOENIX_ABSORBER_Y_PCT > 0
            var keep_y = PHOENIX_ONE_Y - PHOENIX_ABSORBER_Y;
            var row_ty = dr < 0 ? PHOENIX_GEOM_SUBGRID_HALO : PHOENIX_GEOM_SUBGRID_N_R + PHOENIX_GEOM_SUBGRID_HALO - 1;
            var src_idy = row_ty * width + dst_col;
            for (int k = 0; k < len; k++)
                subgrids[subgrid][dst_off + k] = subgrids[subgrid][src_idy + k] * keep_y;
        #else
            for (int k = 0; k < len; k++)
                subgrids[subgrid][dst_off + k] = subgrids[subgrid][dst_off + k] - subgrids[subgrid][dst_off + k];
        #endif
    }
    else
    {
        var r_new = uint(R + dr) % uint(PHOENIX_GEOM_SUBGRIDS_ROWS);
        var c_new = uint(C + dc) % uint(PHOENIX_GEOM_SUBGRIDS_COLUMNS);
        var src_sg = r_new * PHOENIX_GEOM_SUBGRIDS_COLUMNS + c_new;
        for (int k = 0; k < len; k++)
            subgrids[subgrid][dst_off + k] = subgrids[src_sg][src_off + k];
    }
