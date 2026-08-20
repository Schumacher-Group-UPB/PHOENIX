# PHOENIX DSL kernel -- reduce_extrema_blocks_complex (pass 1: min/max of
# |z|^2 over a complex field)
#
# Op-for-op mirror of `reduce_extrema_blocks<T>` (subplan 07, D-33). Identical
# to reduce_extrema_blocks_real.dsl except the pre-reduction map is |z|^2.

-- Input --
data : complex64 | complex32 & matrix
-- Output --
partials : float64 | float32 & matrix
-- Shared --
sdata : float64 | float32
-- Kernel --
    var v = cabs2(data[i]);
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
