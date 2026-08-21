# PHOENIX DSL kernel -- reduce_finish_real (pass 2: reduce real partials)
#
# Op-for-op mirror of `reduce_sum_finish<Acc>` for a real
# accumulator. One block (256 threads) sums the per-block partials with a
# strided loop, then the same fixed binary-tree groupshared reduce. Linear
# skeleton geometry {num_partials, 1, 0, 0, num_partials}; `row_stride` is
# num_partials.

-- Input --
partials : float64 | float32 | float16 & matrix
-- Output --
out : float64 | float32 | float16 & matrix
-- Shared --
sdata : float64 | float32
-- Kernel --
    var local = partials[0] - partials[0];
    for (int j = local_tid; j < row_stride; j += PHOENIX_BLOCK_SIZE)
        local += partials[j];
    sdata[local_tid] = local;
    GroupMemoryBarrierWithGroupSync();
    for (int s = PHOENIX_BLOCK_SIZE / 2; s > 0; s >>= 1)
    {
        if (local_tid < s) sdata[local_tid] += sdata[local_tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid == 0) out[0] = sdata[0];
