# PHOENIX DSL kernel -- reduce_blocks_real (pass 1: block-reduce a real field)
#
# A real element type. The pre-reduction map is baked: PHOENIX_REDUCE_ABS2 1 =
# |x|^2 (norm), 0 = identity (plain sum). Fixed block size (the dispatcher
# launches 256 threads), fixed binary-tree order over groupshared -> the same
# input always yields the same result (deterministic single-backend reduction).
# Pass 2 (reduce_finish_real) reduces the per-block partials.
#
# Linear skeleton: `i` runs over the whole buffer, `local_tid`/`group_id`
# identify the thread within its block.

-- Input --
data : float64 | float32 | float16 & matrix
-- Output --
partials : float64 | float32 | float16 & matrix
-- Shared --
sdata : float64 | float32
-- Kernel --
    #if PHOENIX_REDUCE_STRIDED
        var idx = (i / PHOENIX_REDUCE_COLS) * PHOENIX_REDUCE_STRIDE + (i % PHOENIX_REDUCE_COLS);
    #else
        var idx = i;
    #endif
    // Out-of-range threads (a partially filled last block) contribute the sum
    // identity (0) instead of reading past the buffer.
    var in_range = i < phx_domain;
    var idx_safe = in_range ? idx : 0;
    #if PHOENIX_REDUCE_ABS
        // |x| without a type-specific sqrt: `zero` is the element's own 0.
        var zero  = data[idx_safe] - data[idx_safe];
        var mag   = data[idx_safe] < zero ? zero - data[idx_safe] : data[idx_safe];
        var local = in_range ? mag : zero;
    #elif PHOENIX_REDUCE_ABS2
        var local = in_range ? data[idx_safe] * data[idx_safe] : data[idx_safe] - data[idx_safe];
    #else
        var local = in_range ? data[idx_safe] : data[idx_safe] - data[idx_safe];
    #endif
    sdata[local_tid] = local;
    GroupMemoryBarrierWithGroupSync();
#if PHOENIX_TARGET_CUDA
    // Shared tree down to one warp's worth of partials, then a barrier-free
    // shuffle finish. CUDA's wave size is 32, so the shuffle is well-defined;
    // Vulkan keeps the portable shared-tree path (its subgroup size is a device
    // property, not a compile-time 32).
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
