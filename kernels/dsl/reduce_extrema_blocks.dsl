# PHOENIX DSL kernel -- reduce_extrema_blocks (pass 1: min/max of |x|^2 over a
# field)
#
# Each block
# reduces its slice to one {min, max} pair. The pair is emitted as
# two consecutive reals (partials[2*block] = lo, [+1] = hi) so the buffer stays
# a plain real matrix; min and max are reduced in two separate trees over the
# identical binary-tree order, which is bit-identical to a pair combine
# (every element's {lo,hi} is {v,v}, so the pair reduce factorizes). Pass 2:
# reduce_extrema_finish.
#
# One body, two element families: `$T` is the input field's type list (complex
# or real) and `$P` the partials buffer's (always real, but the two callers
# declare different lists). The pre-reduction map `abs2` is overloaded in the
# prelude for both complex<T> (r^2 + i^2) and real T (x*x), so the same body
# emits |z|^2 for the complex instantiation and x^2 for the real one.

-- Input --
data : $T & matrix
-- Output --
partials : $P & matrix
-- Shared --
sdata : float64 | float32
-- Kernel --
    #if PHOENIX_REDUCE_STRIDED
        var idx = (i / PHOENIX_REDUCE_COLS) * PHOENIX_REDUCE_STRIDE + (i % PHOENIX_REDUCE_COLS);
    #else
        var idx = i;
    #endif
    // Out-of-range threads duplicate element 0: min/max are idempotent under
    // duplication, so the trailing partial block stays neutral.
    var idx_safe = (i < phx_domain) ? idx : 0;
    // Pre-reduction map, baked by the JIT as PHOENIX_REDUCE_MAP:
    //   0 = |x|^2 (default)   1 = Re(x)   2 = Im(x)   3 = |x|
    // (undefined collapses to 0, i.e. the historical abs2 behaviour).
    #if PHOENIX_REDUCE_MAP == 1
        var v = reval(data[idx_safe]);
    #elif PHOENIX_REDUCE_MAP == 2
        var v = imval(data[idx_safe]);
    #elif PHOENIX_REDUCE_MAP == 3
        var v = sqrt(abs2(data[idx_safe]));
    #else
        var v = abs2(data[idx_safe]);
    #endif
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
