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

#include <algorithm>
#include <limits>

#include "core/types.hpp"

namespace PHOENIX::Reduce {

constexpr Type::uint32 kBlockSize = 256; ///< threads per block baked into the DSL reduce kernels

/**
 * @brief Reals one stats pass-1 block emits, interleaved per block:
 * {abs2_min, abs2_max, re_min, re_max, im_min, im_max, abs_sum}. The host
 * readback decode and the DSL bodies share this order.
 */
constexpr Type::uint32 kStatsChannelCount = 7;

/**
 * @brief {lo, hi} extremes of abs2 over a buffer (the flat-pair layout of the DSL
 * reduce_extrema kernels). Dispatcher scratch sizing + readback only.
 */
struct MinMax {
    Type::real lo; ///< the minimum of |x|^2
    Type::real hi; ///< the maximum of |x|^2
};

/**
 * @brief Every per-matrix summary stat one fused two-pass reduction produces
 * (E1 D-E1-3). One launch pair + one readback replaces the four independent
 * min/max/|z| reductions the old stats path issued.
 *
 * The x_min/x_max fields are raw (not magnitudes); a follow-up square root
 * yields |x| (see SolverMatrixSource::fillStats). `abs_sum` is the sum of |x|
 * whose mean is abs_sum / (rows*cols), accumulated over the subgrid interiors.
 */
struct Stats {
    Type::real abs2_min = std::numeric_limits<Type::real>::max();  ///< min |z|^2
    Type::real abs2_max = std::numeric_limits<Type::real>::lowest(); ///< max |z|^2
    Type::real re_min = std::numeric_limits<Type::real>::max();    ///< min Re(z)
    Type::real re_max = std::numeric_limits<Type::real>::lowest(); ///< max Re(z)
    Type::real im_min = std::numeric_limits<Type::real>::max();    ///< min Im(z)
    Type::real im_max = std::numeric_limits<Type::real>::lowest(); ///< max Im(z)
    Type::real abs_sum = Type::real( 0 );                          ///< sum |z|

    /** @brief Fold another stats set (e.g. the next subgrid) into this one. */
    void merge( const Stats& o ) {
        abs2_min = std::min( abs2_min, o.abs2_min );
        abs2_max = std::max( abs2_max, o.abs2_max );
        re_min = std::min( re_min, o.re_min );
        re_max = std::max( re_max, o.re_max );
        im_min = std::min( im_min, o.im_min );
        im_max = std::max( im_max, o.im_max );
        abs_sum += o.abs_sum;
    }
};

} // namespace PHOENIX::Reduce
