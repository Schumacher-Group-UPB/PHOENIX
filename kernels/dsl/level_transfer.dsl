# PHOENIX DSL kernel -- level_transfer (refinement-zone transfers between level atlases)
#
# ONE THREAD PER TABLE ENTRY. The tables are the integer index lists of the host zone model
# (Zones::PatchHierarchy): flat memory indices of one state component in the destination and source
# atlas (or base grid), including the halo. The kernel is one body for the four transfers of a
# superstep, selected by the baked `PHOENIX_TRANSFER_MODE`:
#
#   0 zero       dst[dst_idx[i]] = 0                      cells outside every block
#   1 copy       dst[dst_idx[i]] = dst[src_idx[i]]        non-owner copies of a core cell (same atlas)
#   2 interpolate dst[dst_idx[i]] = sum_j src[src_idx[16 i + j]] * weights[16 type_idx[i] + j]
#                                                        ring cell from the parent (bicubic, by child parity)
#   3 restrict   dst[dst_idx[i]] = sum_j src[src_idx[T i + j]] * weights[j]
#                                                        parent cell from its children, T = taps^2 (4 or 16)
#
# `PHOENIX_TRANSFER_TAPS` is the number of source cells per entry (16 for interpolation, T for the
# restriction). The weights are in the run's real precision. Entries of one table never write a cell
# another entry of the same launch reads, so the launch order inside a table does not matter. Every
# binding is supplied on every launch; the ones a mode does not read are compiled out.
#
# Linear skeleton geometry {entries, 1, 0, 0, entries}: `i` is the flat thread index and
# `phx_domain` the entry count.

-- Input --
src : complex64 | complex32 & matrix
dst_idx : int32 & matrix
src_idx : int32 & matrix
type_idx : int32 & matrix
weights : float64 | float32 & matrix
-- Output --
dst : complex64 | complex32 & matrix
-- Kernel --
    if (i >= phx_domain) return;
    #if PHOENIX_TRANSFER_MODE == 0
        var zero = weights[0] - weights[0];
        dst[dst_idx[i]] = cmake(zero, zero);
    #elif PHOENIX_TRANSFER_MODE == 1
        dst[dst_idx[i]] = dst[src_idx[i]];
    #elif PHOENIX_TRANSFER_MODE == 2
        const int sbase = i * PHOENIX_TRANSFER_TAPS;
        const int wbase = type_idx[i] * PHOENIX_TRANSFER_TAPS;
        var acc = src[src_idx[sbase]] * weights[wbase];
        for (int j = 1; j < PHOENIX_TRANSFER_TAPS; ++j)
            acc = acc + src[src_idx[sbase + j]] * weights[wbase + j];
        dst[dst_idx[i]] = acc;
    #else
        const int sbase = i * PHOENIX_TRANSFER_TAPS;
        var acc = src[src_idx[sbase]] * weights[0];
        for (int j = 1; j < PHOENIX_TRANSFER_TAPS; ++j)
            acc = acc + src[src_idx[sbase + j]] * weights[j];
        dst[dst_idx[i]] = acc;
    #endif
