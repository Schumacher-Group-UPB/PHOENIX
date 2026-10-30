# PHOENIX DSL kernel -- halo_sync (cross-subgrid halo copy)
#
# ONE THREAD PER COPIED ELEMENT. The map stores one entry per element, 4 ints
# `{dir, src_off, dst_off, sg}`: `dir` encodes the neighbour as (dr+1)*3+(dc+1),
# `src_off` / `dst_off` are the element's offsets in the padded subgrid's linear
# space and `sg` is the TARGET subgrid. The map is shared by all subgrids and is
# pre-expanded on the host (buildHaloCopies), so this kernel has no loop, no
# run-length and no span arithmetic: thread i copies exactly element i.
#
# Why per element rather than per span: the span form launched one thread per
# contiguous run, which for a 512^2 subgrid meant ~1k threads (a few blocks) for
# ~8k elements, each thread walking a serial copy loop. That is launch-latency
# bound at ~1.5 % of the device's bandwidth, and the loop had to re-read the
# subgrid pointer array through `T**` after every store (the store may alias the
# pointer array), serialising two dependent global loads per element. One thread
# per element gives a fully coalesced map read (one 16-byte entry per thread), a
# fully coalesced copy, and the pointer is loaded once into a register.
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
# Whole-grid skeleton (geometry {elements, 1, 0, 0, elements}); the
# cross-subgrid geometry (subgrid dims, layout, periodic flags) is baked.

-- Input --
subgrids : $T & matrix*
halo_map : int32 & matrix
-- Kernel --
    var s = i * 4;
    var dir = halo_map[s];
    var src_off = halo_map[s + 1];
    var dst_off = halo_map[s + 2];
    var sg = halo_map[s + 3];
    var R = sg / PHOENIX_GEOM_SUBGRIDS_COLUMNS;
    var C = sg % PHOENIX_GEOM_SUBGRIDS_COLUMNS;
    var dr = dir / 3 - 1;
    var dc = dir % 3 - 1;
    // Loaded once into a register: indexing the pointer array inside a branch
    // that also stores through it forces a reload (the compiler cannot prove the
    // store does not alias the array).
    var dst_ptr = subgrids[sg];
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
    #if PHOENIX_ABSORBER_X_PCT > 0
        var keep_x = PHOENIX_ONE_X - PHOENIX_ABSORBER_X;
    #endif
    #if PHOENIX_ABSORBER_Y_PCT > 0
        var keep_y = PHOENIX_ONE_Y - PHOENIX_ABSORBER_Y;
    #endif
    // True when this span's column neighbour lies outside the subgrid layout,
    // i.e. the X direction is a WALL here (zero or absorber). An interior
    // subgrid boundary is a copy, exactly like a periodic wrap.
    var x_is_wall = !px && (C + dc < 0 || C + dc >= PHOENIX_GEOM_SUBGRIDS_COLUMNS);
    if (x_is_wall)
    {
        #if PHOENIX_ABSORBER_X_PCT > 0
            // Nearest interior row/column, i.e. the boundary-adjacent cell. The
            // ghost is a constant (1-coefficient) extension of it (a Robin /
            // impedance wall), held fixed for the whole step. Both indices are
            // INTERIOR, so this branch never reads a cell another thread writes.
            var row_t = dr < 0 ? PHOENIX_GEOM_SUBGRID_HALO
                       : (dr > 0 ? PHOENIX_GEOM_SUBGRID_N_R + PHOENIX_GEOM_SUBGRID_HALO - 1 : dst_row);
            var col_t = dc < 0 ? PHOENIX_GEOM_SUBGRID_HALO : PHOENIX_GEOM_SUBGRID_N_C + PHOENIX_GEOM_SUBGRID_HALO - 1;
            var src_idx = row_t * width + col_t;
            dst_ptr[dst_off] = dst_ptr[src_idx] * keep_x;
        #else
            // Exact zero of the element type (self-subtraction, the codebase's
            // established pattern — `= 0` does not convert to complex in Slang).
            dst_ptr[dst_off] = dst_ptr[dst_off] - dst_ptr[dst_off];
        #endif
    }
    else if (!py && (R + dr < 0 || R + dr >= PHOENIX_GEOM_SUBGRIDS_ROWS))
    {
        #if PHOENIX_ABSORBER_Y_PCT > 0
            var row_ty = dr < 0 ? PHOENIX_GEOM_SUBGRID_HALO : PHOENIX_GEOM_SUBGRID_N_R + PHOENIX_GEOM_SUBGRID_HALO - 1;
            if (dc == 0)
            {
                // Column is interior already: the sample is unambiguous.
                dst_ptr[dst_off] = dst_ptr[row_ty * width + dst_col] * keep_y;
            }
            else
            {
                // CORNER of a corner span. The sample column must NOT be the
                // ghost column of this subgrid: that cell is written by the
                // X-direction work of this same launch, so reading it would make
                // the corner's value depend on thread scheduling. Compose the two
                // rules instead — take the row from the Y wall and the column
                // from whatever the X direction puts there:
                //   X is a copy (internal boundary or periodic wrap) -> that
                //       neighbour's INTERIOR column,
                //   absorber X -> the adjacent interior column, scaled by keep_x,
                //   zero X     -> an exact zero (a double wall reflects nothing).
                if (!x_is_wall)
                {
                    var c_new_xy = uint(C + dc) % uint(PHOENIX_GEOM_SUBGRIDS_COLUMNS);
                    var src_sgx = R * PHOENIX_GEOM_SUBGRIDS_COLUMNS + c_new_xy;
                    dst_ptr[dst_off] = subgrids[src_sgx][row_ty * width + (src_off % width)] * keep_y;
                }
                else
                {
                    #if PHOENIX_ABSORBER_X_PCT > 0
                        var col_tc = dc < 0 ? PHOENIX_GEOM_SUBGRID_HALO : PHOENIX_GEOM_SUBGRID_N_C + PHOENIX_GEOM_SUBGRID_HALO - 1;
                        dst_ptr[dst_off] = dst_ptr[row_ty * width + col_tc] * keep_x * keep_y;
                    #else
                        dst_ptr[dst_off] = dst_ptr[dst_off] - dst_ptr[dst_off];
                    #endif
                }
            }
        #else
            dst_ptr[dst_off] = dst_ptr[dst_off] - dst_ptr[dst_off];
        #endif
    }
    else
    {
        var r_new = uint(R + dr) % uint(PHOENIX_GEOM_SUBGRIDS_ROWS);
        var c_new = uint(C + dc) % uint(PHOENIX_GEOM_SUBGRIDS_COLUMNS);
        var src_sg = r_new * PHOENIX_GEOM_SUBGRIDS_COLUMNS + c_new;
        var src_ptr = subgrids[src_sg];
        dst_ptr[dst_off] = src_ptr[src_off];
    }
