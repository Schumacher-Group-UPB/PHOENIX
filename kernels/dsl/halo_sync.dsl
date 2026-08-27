# PHOENIX DSL kernel -- halo_sync (cross-subgrid halo copy)
#
# Op-for-op mirror of `synchronize_halos<T>`. One thread per (subgrid, halo-map
# entry): the halo map gives, for each ring of the target subgrid, the source
# (fr,fc) and target (tr,tc) cell coordinates; each target cell is copied from
# the neighbour subgrid (or zeroed when it crosses a non-periodic boundary).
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
# Whole-grid skeleton (geometry {halo_num * subgrids, 1, 0, 0, ...}); the
# cross-subgrid geometry (subgrid dims, layout, periodic flags) is baked.

-- Input --
subgrids : $T & matrix*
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
        // Exact zero of the element type (self-subtraction, the codebase's
        // established pattern — `= 0` does not convert to complex in Slang).
        subgrids[subgrid][tr * width + tc] = subgrids[subgrid][tr * width + tc] - subgrids[subgrid][tr * width + tc];
    }
    else
    {
        var r_new = uint(R + dr) % uint(PHOENIX_GEOM_SUBGRIDS_ROWS);
        var c_new = uint(C + dc) % uint(PHOENIX_GEOM_SUBGRIDS_COLUMNS);
        subgrids[subgrid][tr * width + tc] = subgrids[r_new * PHOENIX_GEOM_SUBGRIDS_COLUMNS + c_new][fr * width + fc];
    }
