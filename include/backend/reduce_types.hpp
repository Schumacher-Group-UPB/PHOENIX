#pragma once

// Host-side constants/layout of the two-pass block reduction (subplans 07/16,
// D-33). The DSL reduce kernels are emitted with this block size (baked as
// PHOENIX_BLOCK_SIZE) and store the {min, max} of abs2 as a flat pair of
// consecutive reals (partials[2*block] = lo, [2*block+1] = hi). This header is
// the single host source of those facts — the DSL copies live in the .dsl
// bodies and must stay in sync (the parser test pins the round-trip).

#include "cuda/typedef.cuh"

namespace PHOENIX::Reduce {

constexpr Type::uint32 kBlockSize = 256;

// {lo, hi} extremes of abs2 over a buffer (the flat-pair layout of the DSL
// reduce_extrema kernels). Dispatcher scratch sizing + readback only.
struct MinMax {
    Type::real lo;
    Type::real hi;
};

} // namespace PHOENIX::Reduce
