# PHOENIX DSL kernel -- reduce_blocks_real (pass 1: block-reduce a real field)
#
# Op-for-op mirror of `reduce_sum_blocks<T, Acc, Map>` with
# a real element type. The pre-reduction map is baked: PHOENIX_REDUCE_ABS2 1 =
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
    #if PHOENIX_REDUCE_ABS2
        var local = data[i] * data[i];
    #else
        var local = data[i];
    #endif
    sdata[local_tid] = local;
    GroupMemoryBarrierWithGroupSync();
    for (int s = PHOENIX_BLOCK_SIZE / 2; s > 0; s >>= 1)
    {
        if (local_tid < s) sdata[local_tid] += sdata[local_tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid == 0) partials[group_id] = sdata[0];
