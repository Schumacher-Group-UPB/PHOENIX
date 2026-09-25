# PHOENIX DSL kernel -- reduce_blocks_abs_complex (pass 1: sum of |z| over a
# complex field)
#
# Same structure as
# reduce_blocks_abs2_complex.dsl, but the pre-reduction map is the magnitude
# |z| = sqrt(|z|^2) instead of |z|^2, so the block sum yields the mean-magnitude
# numerator. The accumulator (and hence each block partial) is real. Pass 2:
# reduce_finish_real.

-- Input --
data : complex64 | complex32 & matrix
-- Output --
partials : float64 | float32 & matrix
-- Shared --
sdata : float64 | float32
-- Kernel --
    #if PHOENIX_REDUCE_STRIDED
        var idx = (i / PHOENIX_REDUCE_COLS) * PHOENIX_REDUCE_STRIDE + (i % PHOENIX_REDUCE_COLS);
    #else
        var idx = i;
    #endif
    var in_range = i < phx_domain;
    var idx_safe = in_range ? idx : 0;
    var v = sqrt(cabs2(data[idx_safe]));
    sdata[local_tid] = in_range ? v : v - v;
    GroupMemoryBarrierWithGroupSync();
#if PHOENIX_TARGET_CUDA
    // Shared tree down to one warp's worth of partials, then a barrier-free
    // shuffle finish (CUDA wave size is 32). Vulkan keeps the shared-tree path.
    for (int s = PHOENIX_BLOCK_SIZE / 2; s >= 32; s >>= 1)
    {
        if (local_tid < s) sdata[local_tid] += sdata[local_tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid < 32)
    {
        var v = sdata[local_tid];
        [unroll]
        for (int s = 16; s > 0; s >>= 1)
        {
            var other = WaveReadLaneAt(v, (local_tid + s) & 31);
            if (local_tid < s) v += other;
        }
        if (local_tid == 0) partials[group_id] = v;
    }
#else
    for (int s = PHOENIX_BLOCK_SIZE / 2; s > 0; s >>= 1)
    {
        if (local_tid < s) sdata[local_tid] += sdata[local_tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid == 0) partials[group_id] = sdata[0];
#endif
