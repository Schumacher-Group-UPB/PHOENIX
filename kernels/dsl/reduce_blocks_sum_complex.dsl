# PHOENIX DSL kernel -- reduce_blocks_sum_complex (pass 1: plain complex sum)
#
# Op-for-op mirror of `reduce_sum_blocks<T, Acc, Map>` with
# Map = identity over a complex field: each block sums its slice into one
# complex partial. Fixed block size + fixed binary-tree order (same rationale
# as reduce_blocks_real.dsl). Pass 2: reduce_finish_complex.

-- Input --
data : complex64 | complex32 & matrix
-- Output --
partials : complex64 | complex32 & matrix
-- Shared --
sdata : complex64 | complex32
-- Kernel --
    sdata[local_tid] = data[i];
    GroupMemoryBarrierWithGroupSync();
    // NOTE: the shuffle finish used by the real reduce kernels is not available
    // here: WaveReadLaneAt has no overload for the prelude's complex<T> struct
    // (only scalars/vectors/matrices). The portable shared-memory tree stays.
    for (int s = PHOENIX_BLOCK_SIZE / 2; s > 0; s >>= 1)
    {
        if (local_tid < s) sdata[local_tid] = cadd(sdata[local_tid], sdata[local_tid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid == 0) partials[group_id] = sdata[0];
