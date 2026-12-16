# PHOENIX DSL kernel -- reduce_stats_finish (pass 2: fold the stats partials)
#
# One block folds the interleaved per-block stats partials (channel order in
# reduce_stats_blocks.dsl) into seven scalars at out[0..6]. The min/max identity
# sentinels lo_init/hi_init are baked by the JIT; `out` may alias `partials`,
# which is safe because every thread has loaded its partials before the shared
# tree starts and only thread 0 writes out, after the final barrier.

-- Input --
partials : $P & matrix
lo_init : float64 | float32
hi_init : float64 | float32
-- Output --
out : $P & matrix
-- Shared --
s_abs2_min : float64 | float32
s_abs2_max : float64 | float32
s_re_min : float64 | float32
s_re_max : float64 | float32
s_im_min : float64 | float32
s_im_max : float64 | float32
s_abs_sum : float64 | float32
-- Kernel --
    var amin = lo_init;
    var amax = hi_init;
    var rmin = lo_init;
    var rmax = hi_init;
    var imin = lo_init;
    var imax = hi_init;
    var asum = partials[6] - partials[6];
    for (int j = local_tid; j < row_stride; j += PHOENIX_BLOCK_SIZE)
    {
        amin = min(amin, partials[7 * j + 0]);
        amax = max(amax, partials[7 * j + 1]);
        rmin = min(rmin, partials[7 * j + 2]);
        rmax = max(rmax, partials[7 * j + 3]);
        imin = min(imin, partials[7 * j + 4]);
        imax = max(imax, partials[7 * j + 5]);
        asum = asum + partials[7 * j + 6];
    }
    s_abs2_min[local_tid] = amin;
    s_abs2_max[local_tid] = amax;
    s_re_min[local_tid] = rmin;
    s_re_max[local_tid] = rmax;
    s_im_min[local_tid] = imin;
    s_im_max[local_tid] = imax;
    s_abs_sum[local_tid] = asum;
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
        out[0] = s_abs2_min[0];
        out[1] = s_abs2_max[0];
        out[2] = s_re_min[0];
        out[3] = s_re_max[0];
        out[4] = s_im_min[0];
        out[5] = s_im_max[0];
        out[6] = s_abs_sum[0];
    }
