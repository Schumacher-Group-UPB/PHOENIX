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
    #ifndef PHOENIX_WALL_X
        #define PHOENIX_WALL_X 0
    #endif
    #ifndef PHOENIX_WALL_Y
        #define PHOENIX_WALL_Y 0
    #endif
    // Wall rules. `PHOENIX_WALL_{X,Y}` selects the rule of a non-periodic axis:
    //   0 zero       exact zero (also an absorber with coefficient 0)
    //   2 absorber   (1 - coefficient) times the boundary-adjacent interior value
    //   3 Dirichlet  the constant `PHOENIX_WALL_*_VALUE`
    //   4 Neumann    the mirror image of the interior value plus the flux term
    //                `PHOENIX_WALL_*_SLOPE * (2 depth - 1)`, depth = 1 at the first ghost
    // `PHOENIX_ABSORBER_*` / `PHOENIX_ONE_*` / `PHOENIX_WALL_*_VALUE` /
    // `PHOENIX_WALL_*_SLOPE` are scalars spelled in the element's own scalar
    // type (0.5f vs 0.5), because the generic complex operators only match an
    // exactly-typed scalar. The integer flux multiplier promotes to that type.
    #if PHOENIX_WALL_X != 0 || PHOENIX_WALL_Y != 0
        // Geometry needed to find the cell ADJACENT to a boundary span (the halo
        // map's `src_off` points at the periodic wrap source, which is the wrong
        // side for a non-periodic wall).
        var width = PHOENIX_GEOM_SUBGRID_N_C + 2 * PHOENIX_GEOM_SUBGRID_HALO;
        var dst_row = dst_off / width;
        var dst_col = dst_off % width;
    #endif
    #if PHOENIX_WALL_X == 2
        var keep_x = PHOENIX_ONE_X - PHOENIX_ABSORBER_X;
    #endif
    #if PHOENIX_WALL_Y == 2
        var keep_y = PHOENIX_ONE_Y - PHOENIX_ABSORBER_Y;
    #endif
    // True when this span's column neighbour lies outside the subgrid layout,
    // i.e. the X direction is a WALL here (any non-periodic rule). An interior
    // subgrid boundary is a copy, exactly like a periodic wrap.
    var x_is_wall = !px && (C + dc < 0 || C + dc >= PHOENIX_GEOM_SUBGRIDS_COLUMNS);
    if (x_is_wall)
    {
        #if PHOENIX_WALL_X != 0
            // Nearest interior row. Every rule reads or writes INTERIOR cells and
            // ghosts only, so this branch never reads a cell another thread
            // writes. Corner spans sample the row of the nearest interior cell.
            var row_t = dr < 0 ? PHOENIX_GEOM_SUBGRID_HALO
                       : (dr > 0 ? PHOENIX_GEOM_SUBGRID_N_R + PHOENIX_GEOM_SUBGRID_HALO - 1 : dst_row);
        #endif
        #if PHOENIX_WALL_X == 2
            // The ghost is a constant (1-coefficient) extension of the nearest
            // interior column (a Robin / impedance wall), held fixed for the step.
            var col_t = dc < 0 ? PHOENIX_GEOM_SUBGRID_HALO : PHOENIX_GEOM_SUBGRID_N_C + PHOENIX_GEOM_SUBGRID_HALO - 1;
            dst_ptr[dst_off] = dst_ptr[row_t * width + col_t] * keep_x;
        #elif PHOENIX_WALL_X == 3
            var adj_x = dc < 0 ? PHOENIX_GEOM_SUBGRID_HALO : PHOENIX_GEOM_SUBGRID_N_C + PHOENIX_GEOM_SUBGRID_HALO - 1;
            var ref_x = dst_ptr[row_t * width + adj_x];
            dst_ptr[dst_off] = (ref_x - ref_x) + PHOENIX_WALL_X_VALUE;
        #elif PHOENIX_WALL_X == 4
            // Mirror column about the wall face, then the flux term: the ghost at
            // depth d lies 2 d - 1 half-cells beyond its mirror image.
            var col_m = dc < 0 ? 2 * PHOENIX_GEOM_SUBGRID_HALO - 1 - dst_col
                       : 2 * (PHOENIX_GEOM_SUBGRID_N_C + PHOENIX_GEOM_SUBGRID_HALO) - 1 - dst_col;
            var depth_x = dc < 0 ? PHOENIX_GEOM_SUBGRID_HALO - dst_col
                         : dst_col - (PHOENIX_GEOM_SUBGRID_N_C + PHOENIX_GEOM_SUBGRID_HALO) + 1;
            dst_ptr[dst_off] = dst_ptr[row_t * width + col_m] + PHOENIX_WALL_X_SLOPE * (2 * depth_x - 1);
        #else
            // Exact zero of the element type (self-subtraction, the codebase's
            // established pattern — `= 0` does not convert to complex in Slang).
            dst_ptr[dst_off] = dst_ptr[dst_off] - dst_ptr[dst_off];
        #endif
    }
    else if (!py && (R + dr < 0 || R + dr >= PHOENIX_GEOM_SUBGRIDS_ROWS))
    {
        #if PHOENIX_WALL_Y != 0
            // Row feeding the ghost: the boundary-adjacent row, or its mirror image
            // about the wall face for a Neumann wall.
            #if PHOENIX_WALL_Y == 4
                var row_ty = dr < 0 ? 2 * PHOENIX_GEOM_SUBGRID_HALO - 1 - dst_row
                            : 2 * (PHOENIX_GEOM_SUBGRID_N_R + PHOENIX_GEOM_SUBGRID_HALO) - 1 - dst_row;
                var depth_y = dr < 0 ? PHOENIX_GEOM_SUBGRID_HALO - dst_row
                             : dst_row - (PHOENIX_GEOM_SUBGRID_N_R + PHOENIX_GEOM_SUBGRID_HALO) + 1;
            #else
                var row_ty = dr < 0 ? PHOENIX_GEOM_SUBGRID_HALO : PHOENIX_GEOM_SUBGRID_N_R + PHOENIX_GEOM_SUBGRID_HALO - 1;
            #endif
            // The sample column must NOT be a ghost column of this subgrid: that
            // cell is written by the X-direction work of this same launch, so
            // reading it would make a corner's value depend on thread scheduling.
            // dc == 0 is an interior column already; a corner span takes the
            // INTERIOR column of the X neighbour (this branch is only reached
            // when X is a copy, an X wall is handled above).
            var src_sgy = dc == 0 ? sg : R * PHOENIX_GEOM_SUBGRIDS_COLUMNS + int(uint(C + dc) % uint(PHOENIX_GEOM_SUBGRIDS_COLUMNS));
            var src_y = subgrids[src_sgy][row_ty * width + (dc == 0 ? dst_col : src_off % width)];
            #if PHOENIX_WALL_Y == 2
                dst_ptr[dst_off] = src_y * keep_y;
            #elif PHOENIX_WALL_Y == 3
                dst_ptr[dst_off] = (src_y - src_y) + PHOENIX_WALL_Y_VALUE;
            #else
                dst_ptr[dst_off] = src_y + PHOENIX_WALL_Y_SLOPE * (2 * depth_y - 1);
            #endif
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
