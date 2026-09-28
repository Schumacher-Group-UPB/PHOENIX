# PHOENIX DSL kernel -- reduce_stats_blocks (pass 1: per-block stats partials)
#
# One block reduces its slice to seven per-block partials, written interleaved
# as partials[7 * group_id + ch]:
#   0 = min |z|^2   1 = max |z|^2   2 = min Re   3 = max Re
#   4 = min Im      5 = max Im      6 = sum |z|
# so a whole matrix's per-tick stats are one launch + one readback instead of
# four independent reductions (E1 D-E1-3). Pass 2: reduce_stats_finish.
#
# One body, two element families: `$T` is the field's type list (complex or
# real) and `$P` the partials' (always real, but the two callers declare
# different lists). The pre-reduction accessors abs2/reval/imval are overloaded
# in the prelude for complex<T> and real T, so the same body emits |z|^2, Re and
# Im for both. Out-of-range threads duplicate element 0 (min/max are idempotent
# under duplication) and contribute 0 to the |z| sum, so a partially-filled
# trailing block stays neutral.

-- Input --
data : $T & matrix
-- Output --
partials : $P & matrix
-- Shared --
s_abs2_min : float64 | float32
s_abs2_max : float64 | float32
s_re_min : float64 | float32
s_re_max : float64 | float32
s_im_min : float64 | float32
s_im_max : float64 | float32
s_abs_sum : float64 | float32
-- Kernel --
    #if PHOENIX_REDUCE_STRIDED
        var idx = (i / PHOENIX_REDUCE_COLS) * PHOENIX_REDUCE_STRIDE + (i % PHOENIX_REDUCE_COLS);
    #else
        var idx = i;
    #endif
    var in_range = i < phx_domain;
    var idx_safe = in_range ? idx : 0;
    var z = data[idx_safe];
    var v_abs2 = abs2(z);
    s_abs2_min[local_tid] = v_abs2;
    s_abs2_max[local_tid] = v_abs2;
    s_re_min[local_tid] = reval(z);
    s_re_max[local_tid] = reval(z);
    s_im_min[local_tid] = imval(z);
    s_im_max[local_tid] = imval(z);
    s_abs_sum[local_tid] = in_range ? sqrt(v_abs2) : v_abs2 - v_abs2;
    GroupMemoryBarrierWithGroupSync();
    for (int s = PHOENIX_BLOCK_SIZE / 2; s > 0; s >>= 1)
    {
        if (local_tid < s)
        {
            s_abs2_min[local_tid] = min(s_abs2_min[local_tid], s_abs2_min[local_tid + s]);
            s_abs2_max[local_tid] = max(s_abs2_max[local_tid], s_abs2_max[local_tid + s]);
            s_re_min[local_tid] = min(s_re_min[local_tid], s_re_min[local_tid + s]);
            s_re_max[local_tid] = max(s_re_max[local_tid], s_re_max[local_tid + s]);
            s_im_min[local_tid] = min(s_im_min[local_tid], s_im_min[local_tid + s]);
            s_im_max[local_tid] = max(s_im_max[local_tid], s_im_max[local_tid + s]);
            s_abs_sum[local_tid] = s_abs_sum[local_tid] + s_abs_sum[local_tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid == 0)
    {
        partials[7 * group_id + 0] = s_abs2_min[0];
        partials[7 * group_id + 1] = s_abs2_max[0];
        partials[7 * group_id + 2] = s_re_min[0];
        partials[7 * group_id + 3] = s_re_max[0];
        partials[7 * group_id + 4] = s_im_min[0];
        partials[7 * group_id + 5] = s_im_max[0];
        partials[7 * group_id + 6] = s_abs_sum[0];
    }
