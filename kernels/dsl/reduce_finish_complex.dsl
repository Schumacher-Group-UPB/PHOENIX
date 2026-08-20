# PHOENIX DSL kernel -- reduce_finish_complex (pass 2: reduce complex partials)
#
# Op-for-op mirror of `reduce_sum_finish<Acc>` (subplan 07, D-33) for a complex
# accumulator (plain-sum path). Same shape as reduce_finish_real.dsl.

-- Input --
partials : complex64 | complex32 & matrix
-- Output --
out : complex64 | complex32 & matrix
-- Shared --
sdata : complex64 | complex32
-- Kernel --
    var local = csub(partials[0], partials[0]);
    for (int j = local_tid; j < row_stride; j += PHOENIX_BLOCK_SIZE)
        local = cadd(local, partials[j]);
    sdata[local_tid] = local;
    GroupMemoryBarrierWithGroupSync();
    for (int s = PHOENIX_BLOCK_SIZE / 2; s > 0; s >>= 1)
    {
        if (local_tid < s) sdata[local_tid] = cadd(sdata[local_tid], sdata[local_tid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid == 0) out[0] = sdata[0];
