# PHOENIX DSL kernel -- halo_sync (cross-subgrid halo copy)
#
# One thread per (subgrid, halo-map span): the map stores contiguous row spans
# `{dir, src_off, dst_off, len}` in the padded subgrid's linear space. `dir`
# encodes the neighbour as (dr+1)*3 + (dc+1); the source subgrid is resolved at
# run time from the target's (R, C) and that direction (or zeroed when the span
# crosses a non-periodic boundary). Copying a whole run keeps the loads/stores
# contiguous, so the compiler can vectorize them, and the map is ~8x smaller than
# the retired per-cell form.
#
# One body, two element families: `$T` is supplied by the caller as either the
# complex list (wavefunction / reservoir / pulse) or the real list (pump /
# potential envelopes). The body is element-type agnostic — it only copies.
#
# The pointer array (`& matrix*`) binds the device array of per-subgrid base
# pointers (T**), so one launch can reach every subgrid. The periodic wrap uses
# unsigned modulo on purpose: it reproduces the AOT's uint32 wraparound
# ((R+dr) with dr = -1 becomes 0xFFFFFFFF, then % rows wraps), which signed
# arithmetic would not.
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
    if ((!px && (C + dc < 0 || C + dc >= PHOENIX_GEOM_SUBGRIDS_COLUMNS)) ||
        (!py && (R + dr < 0 || R + dr >= PHOENIX_GEOM_SUBGRIDS_ROWS)))
    {
        // Exact zero of the element type (self-subtraction, the codebase's
        // established pattern — `= 0` does not convert to complex in Slang).
        for (int k = 0; k < len; k++)
            subgrids[subgrid][dst_off + k] = subgrids[subgrid][dst_off + k] - subgrids[subgrid][dst_off + k];
    }
    else
    {
        var r_new = uint(R + dr) % uint(PHOENIX_GEOM_SUBGRIDS_ROWS);
        var c_new = uint(C + dc) % uint(PHOENIX_GEOM_SUBGRIDS_COLUMNS);
        var src_sg = r_new * PHOENIX_GEOM_SUBGRIDS_COLUMNS + c_new;
        for (int k = 0; k < len; k++)
            subgrids[subgrid][dst_off + k] = subgrids[src_sg][src_off + k];
    }
