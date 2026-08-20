# PHOENIX DSL kernel -- reduce_blocks_abs2_complex (pass 1: norm of a complex
# field)
#
# Op-for-op mirror of `reduce_sum_blocks<T, Acc, Map>` (subplan 07, D-33) with
# Map = |.|^2 over a complex field: the accumulator (and hence each block
# partial) is real. Fixed block size + fixed binary-tree order (same rationale
# as reduce_blocks_real.dsl). Pass 2: reduce_finish_real.

-- Input --
data : complex64 | complex32 & matrix
-- Output --
partials : float64 | float32 & matrix
-- Shared --
sdata : float64 | float32
-- Kernel --
    sdata[local_tid] = cabs2(data[i]);
    GroupMemoryBarrierWithGroupSync();
    for (int s = PHOENIX_BLOCK_SIZE / 2; s > 0; s >>= 1)
    {
        if (local_tid < s) sdata[local_tid] += sdata[local_tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid == 0) partials[group_id] = sdata[0];
