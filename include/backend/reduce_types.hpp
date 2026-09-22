#pragma once

/**
 * @file reduce_types.hpp
 * @brief Host-side constants/layout of the two-pass block reduction.
 *
 * The DSL reduce kernels are emitted with this block size (baked as
 * PHOENIX_BLOCK_SIZE) and store the {min, max} of abs2 as a flat pair of
 * consecutive reals (partials[2*block] = lo, [2*block+1] = hi). This header is
 * the single host source of those facts — the DSL copies live in the .dsl
 * bodies and must stay in sync (the parser test pins the round-trip).
 */

#include "core/types.hpp"

namespace PHOENIX::Reduce {

constexpr Type::uint32 kBlockSize = 256; ///< threads per block baked into the DSL reduce kernels

/**
 * @brief {lo, hi} extremes of abs2 over a buffer (the flat-pair layout of the DSL
 * reduce_extrema kernels). Dispatcher scratch sizing + readback only.
 */
struct MinMax {
    Type::real lo; ///< the minimum of |x|^2
    Type::real hi; ///< the maximum of |x|^2
};

} // namespace PHOENIX::Reduce
