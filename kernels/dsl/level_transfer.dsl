# PHOENIX DSL kernel -- level_transfer (refinement-zone transfers between level atlases)
#
# ONE THREAD PER (TABLE ENTRY, STATE COMPONENT). The tables are the integer index lists of the host zone model
# (Zones::PatchHierarchy): flat memory indices of one state component in the destination and source atlas (or
# base grid), including the halo; every component of a level shares them. Thread `i` handles component
# `c = i / PHOENIX_TRANSFER_ENTRIES` of entry `e = i % PHOENIX_TRANSFER_ENTRIES`, so one launch transfers up to
# four components and each thread runs the arithmetic of one component. (Several components in one thread
# would let the compiler contract the multiply-adds differently and change the last bits.)
# The kernel is one body for the two transfers of a superstep, selected by the baked `PHOENIX_TRANSFER_MODE`:
#
#   0 fill      one table of ZEROS + INTERPS + copy entries, in this order (all cells of an entry kind are disjoint):
#                 e <  ZEROS            dst[dst_idx[e]] = 0                   cells outside every block
#                 e <  ZEROS + INTERPS  k = e - ZEROS
#                                       dst[dst_idx[e]] = sum_j src[src_idx[16 k + j]] * weights[16 type_idx[k] + j]
#                                                                             ring cell from the parent (bicubic, by child parity)
#                 otherwise             dst[dst_idx[e]] = dst[src_idx[16 INTERPS + e - ZEROS - INTERPS]]
#                                                                             non-owner copy of a core cell (same atlas)
#   1 restrict  dst[dst_idx[e]] = sum_j src[src_idx[T e + j]] * weights[j]   parent cell from its children, T = taps^2 (4 or 16)
#   2 add       dst[dst_idx[e]] = dst[dst_idx[e]] + src[dst_idx[e]]                  accumulate a correction (same cell in both atlases)
#   3 diff      dst[dst_idx[e]] = src[dst_idx[e]] - dst[dst_idx[e]]                  the change of a state against its snapshot
#   4 copy      dst[dst_idx[e]] = src[src_idx[e]]                                    a cell kept when the zones of a running simulation change (src: the replaced atlas)
#
# `PHOENIX_TRANSFER_TAPS` is the number of source cells per entry (16 for the interpolation, T for the restriction),
# `PHOENIX_TRANSFER_COMPONENTS` (1..4) the number of component pairs `src<c>` / `dst<c>` the launch transfers. The
# weights are in the run's real precision. Entries of one launch never write a cell another entry reads, so the launch
# order inside a table does not matter. Every binding is supplied on every launch; the ones a component count does not
# read are compiled out.
#
# Linear skeleton geometry {threads, 1, 0, 0, threads}: `i` is the flat thread index and `phx_domain` the thread
# count (entries times components).

-- Input --
src0 : complex64 | complex32 & matrix
src1 : complex64 | complex32 & matrix
src2 : complex64 | complex32 & matrix
src3 : complex64 | complex32 & matrix
dst_idx : int32 & matrix
src_idx : int32 & matrix
type_idx : int32 & matrix
weights : float64 | float32 & matrix
-- Output --
dst0 : complex64 | complex32 & matrix
dst1 : complex64 | complex32 & matrix
dst2 : complex64 | complex32 & matrix
dst3 : complex64 | complex32 & matrix
-- Kernel --
    if (i >= phx_domain) return;
    const int c = i / PHOENIX_TRANSFER_ENTRIES;
    const int e = i - c * PHOENIX_TRANSFER_ENTRIES;
    const int d = dst_idx[e];
    #if PHOENIX_TRANSFER_MODE == 0
        if (e < PHOENIX_TRANSFER_ZEROS) {
            var zero = weights[0] - weights[0];
            var z = cmake(zero, zero);
            if (c == 0) dst0[d] = z;
            #if PHOENIX_TRANSFER_COMPONENTS > 1
                if (c == 1) dst1[d] = z;
            #endif
            #if PHOENIX_TRANSFER_COMPONENTS > 2
                if (c == 2) dst2[d] = z;
            #endif
            #if PHOENIX_TRANSFER_COMPONENTS > 3
                if (c == 3) dst3[d] = z;
            #endif
        } else if (e < PHOENIX_TRANSFER_ZEROS + PHOENIX_TRANSFER_INTERPS) {
            const int k = e - PHOENIX_TRANSFER_ZEROS;
            const int sbase = k * PHOENIX_TRANSFER_TAPS;
            const int wbase = type_idx[k] * PHOENIX_TRANSFER_TAPS;
            var v = src0[src_idx[sbase]];
            #if PHOENIX_TRANSFER_COMPONENTS > 1
                if (c == 1) v = src1[src_idx[sbase]];
            #endif
            #if PHOENIX_TRANSFER_COMPONENTS > 2
                if (c == 2) v = src2[src_idx[sbase]];
            #endif
            #if PHOENIX_TRANSFER_COMPONENTS > 3
                if (c == 3) v = src3[src_idx[sbase]];
            #endif
            var acc = v * weights[wbase];
            for (int j = 1; j < PHOENIX_TRANSFER_TAPS; ++j) {
                const int s = src_idx[sbase + j];
                var u = src0[s];
                #if PHOENIX_TRANSFER_COMPONENTS > 1
                    if (c == 1) u = src1[s];
                #endif
                #if PHOENIX_TRANSFER_COMPONENTS > 2
                    if (c == 2) u = src2[s];
                #endif
                #if PHOENIX_TRANSFER_COMPONENTS > 3
                    if (c == 3) u = src3[s];
                #endif
                acc = acc + u * weights[wbase + j];
            }
            if (c == 0) dst0[d] = acc;
            #if PHOENIX_TRANSFER_COMPONENTS > 1
                if (c == 1) dst1[d] = acc;
            #endif
            #if PHOENIX_TRANSFER_COMPONENTS > 2
                if (c == 2) dst2[d] = acc;
            #endif
            #if PHOENIX_TRANSFER_COMPONENTS > 3
                if (c == 3) dst3[d] = acc;
            #endif
        } else {
            const int s = src_idx[PHOENIX_TRANSFER_INTERPS * PHOENIX_TRANSFER_TAPS + e - PHOENIX_TRANSFER_ZEROS - PHOENIX_TRANSFER_INTERPS];
            if (c == 0) dst0[d] = dst0[s];
            #if PHOENIX_TRANSFER_COMPONENTS > 1
                if (c == 1) dst1[d] = dst1[s];
            #endif
            #if PHOENIX_TRANSFER_COMPONENTS > 2
                if (c == 2) dst2[d] = dst2[s];
            #endif
            #if PHOENIX_TRANSFER_COMPONENTS > 3
                if (c == 3) dst3[d] = dst3[s];
            #endif
        }
    #elif PHOENIX_TRANSFER_MODE == 4
        const int s = src_idx[e];
        var v = src0[s];
        #if PHOENIX_TRANSFER_COMPONENTS > 1
            if (c == 1) v = src1[s];
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 2
            if (c == 2) v = src2[s];
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 3
            if (c == 3) v = src3[s];
        #endif
        if (c == 0) dst0[d] = v;
        #if PHOENIX_TRANSFER_COMPONENTS > 1
            if (c == 1) dst1[d] = v;
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 2
            if (c == 2) dst2[d] = v;
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 3
            if (c == 3) dst3[d] = v;
        #endif
    #elif PHOENIX_TRANSFER_MODE >= 2
        var sv = src0[d];
        var dv = dst0[d];
        #if PHOENIX_TRANSFER_COMPONENTS > 1
            if (c == 1) { sv = src1[d]; dv = dst1[d]; }
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 2
            if (c == 2) { sv = src2[d]; dv = dst2[d]; }
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 3
            if (c == 3) { sv = src3[d]; dv = dst3[d]; }
        #endif
        #if PHOENIX_TRANSFER_MODE == 2
            var rv = dv + sv;
        #else
            var rv = sv - dv;
        #endif
        if (c == 0) dst0[d] = rv;
        #if PHOENIX_TRANSFER_COMPONENTS > 1
            if (c == 1) dst1[d] = rv;
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 2
            if (c == 2) dst2[d] = rv;
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 3
            if (c == 3) dst3[d] = rv;
        #endif
    #else
        const int sbase = e * PHOENIX_TRANSFER_TAPS;
        var v = src0[src_idx[sbase]];
        #if PHOENIX_TRANSFER_COMPONENTS > 1
            if (c == 1) v = src1[src_idx[sbase]];
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 2
            if (c == 2) v = src2[src_idx[sbase]];
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 3
            if (c == 3) v = src3[src_idx[sbase]];
        #endif
        var acc = v * weights[0];
        for (int j = 1; j < PHOENIX_TRANSFER_TAPS; ++j) {
            const int s = src_idx[sbase + j];
            var u = src0[s];
            #if PHOENIX_TRANSFER_COMPONENTS > 1
                if (c == 1) u = src1[s];
            #endif
            #if PHOENIX_TRANSFER_COMPONENTS > 2
                if (c == 2) u = src2[s];
            #endif
            #if PHOENIX_TRANSFER_COMPONENTS > 3
                if (c == 3) u = src3[s];
            #endif
            acc = acc + u * weights[j];
        }
        if (c == 0) dst0[d] = acc;
        #if PHOENIX_TRANSFER_COMPONENTS > 1
            if (c == 1) dst1[d] = acc;
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 2
            if (c == 2) dst2[d] = acc;
        #endif
        #if PHOENIX_TRANSFER_COMPONENTS > 3
            if (c == 3) dst3[d] = acc;
        #endif
    #endif
