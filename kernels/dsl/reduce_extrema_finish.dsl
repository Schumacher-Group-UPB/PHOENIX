# PHOENIX DSL kernel -- reduce_extrema_finish (pass 2: reduce {min, max} pairs)
#
# Op-for-op mirror of `reduce_extrema_finish`. One block
# (256 threads) folds the per-block {lo, hi} pairs (stored as consecutive reals)
# with a strided loop, then the fixed binary-tree reduce per channel. The
# sentinel lo/hi initials are baked by the JIT from the host's real limits
# (lo_init = max, hi_init = lowest) so the result matches the AOT bit for bit.
# Linear skeleton geometry {num_partials, 1, 0, 0, num_partials}; `row_stride`
# is num_partials.

-- Input --
partials : float64 | float32 | float16 & matrix
lo_init : float64 | float32
hi_init : float64 | float32
-- Output --
out : float64 | float32 | float16 & matrix
-- Shared --
sdata : float64 | float32
-- Kernel --
    var lo = lo_init;
    var hi = hi_init;
    for (int j = local_tid; j < row_stride; j += PHOENIX_BLOCK_SIZE)
    {
        lo = min(lo, partials[2 * j]);
        hi = max(hi, partials[2 * j + 1]);
    }
    sdata[local_tid] = lo;
    GroupMemoryBarrierWithGroupSync();
    for (int s = PHOENIX_BLOCK_SIZE / 2; s > 0; s >>= 1)
    {
        if (local_tid < s) sdata[local_tid] = min(sdata[local_tid], sdata[local_tid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid == 0) out[0] = sdata[0];
    sdata[local_tid] = hi;
    GroupMemoryBarrierWithGroupSync();
    for (int s = PHOENIX_BLOCK_SIZE / 2; s > 0; s >>= 1)
    {
        if (local_tid < s) sdata[local_tid] = max(sdata[local_tid], sdata[local_tid + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (local_tid == 0) out[1] = sdata[0];
