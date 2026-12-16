#pragma once

/**
 * @file reduce_types.hpp
 * @brief Host-side constants and layout of the two-pass block reduction.
 *
 * The DSL reduce kernels are emitted with this block size and lay the {min, max} of
 * abs2 out as a flat pair of consecutive reals, so the DSL bodies must stay in sync.
 */

#include <algorithm>
#include <limits>

#include "core/types.hpp"

namespace PHOENIX::Reduce {

constexpr Type::uint32 kBlockSize = 256; ///< threads per block baked into the DSL reduce kernels

constexpr Type::uint32 kStatsChannelCount = 7; ///< Reals one stats pass-1 block emits, in this order: {abs2_min, abs2_max, re_min, re_max, im_min, im_max, abs_sum}.

/**
 * @brief {lo, hi} extremes of abs2 over a buffer, in the flat-pair layout of the DSL
 * reduce_extrema kernels.
 */
struct MinMax {
    Type::real lo; ///< the minimum of |x|^2
    Type::real hi; ///< the maximum of |x|^2
};

/**
 * @brief Every per-matrix summary stat one fused two-pass reduction produces.
 * @note @p re_min / @p re_max / @p im_min / @p im_max are raw, not magnitudes; a follow-up
 * square root yields |x|. `abs_sum` covers the subgrid interiors, so its mean is
 * abs_sum / (rows*cols).
 */
struct Stats {
    Type::real abs2_min = std::numeric_limits<Type::real>::max();  ///< min |z|^2
    Type::real abs2_max = std::numeric_limits<Type::real>::lowest(); ///< max |z|^2
    Type::real re_min = std::numeric_limits<Type::real>::max();    ///< min Re(z)
    Type::real re_max = std::numeric_limits<Type::real>::lowest(); ///< max Re(z)
    Type::real im_min = std::numeric_limits<Type::real>::max();    ///< min Im(z)
    Type::real im_max = std::numeric_limits<Type::real>::lowest(); ///< max Im(z)
    Type::real abs_sum = Type::real( 0 );                          ///< sum |z|

    /**
     * @brief Fold another stats set (e.g. the next subgrid) into this one.
     * @param[in] o [const Stats&] Stats to fold in.
     */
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

}
