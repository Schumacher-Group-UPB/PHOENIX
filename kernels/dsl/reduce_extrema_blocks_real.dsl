# PHOENIX DSL kernel -- reduce_extrema_blocks_real (pass 1: min/max of |x|^2
# over a real field)
#
# Op-for-op mirror of `reduce_extrema_blocks<T>`. Each block
# reduces its slice to one {min, max} pair. The AOT's MinMax pair is emitted as
# two consecutive reals (partials[2*block] = lo, [+1] = hi) so the buffer stays
# a plain real matrix; min and max are reduced in two separate trees over the
# identical binary-tree order, which is bit-identical to the AOT's pair combine
# (every element's {lo,hi} is {v,v}, so the pair reduce factorizes). Pass 2:
# reduce_extrema_finish.

-- Input --
data : float64 | float32 | float16 & matrix
-- Output --
partials : float64 | float32 | float16 & matrix
-- Shared --
sdata : float64 | float32
-- Kernel --
    var v = data[i] * data[i];
    sdata[local_tid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (int s = PHOENIX_BLOCK_SIZE / 2; s > 0; s >>= 1)
    {
        if (local_tid < s) sdata[local_tid] = min(sdata[local_tid], sdata[local_tid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid == 0) partials[2 * group_id] = sdata[0];
    sdata[local_tid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (int s = PHOENIX_BLOCK_SIZE / 2; s > 0; s >>= 1)
    {
        if (local_tid < s) sdata[local_tid] = max(sdata[local_tid], sdata[local_tid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid == 0) partials[2 * group_id + 1] = sdata[0];
