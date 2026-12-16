#pragma once

/**
 * @file fft.hpp
 * @brief Device-side FFT primitives.
 *
 * The concrete backend owns the plan cache, one plan per shape reused across calls, and destroys
 * its plans itself. Buffers are type-erased: the backend reinterprets them by its stored precision
 * ceiling. A transform runs eagerly and blocks until it retires, unless it is handed the recorded
 * plan's StreamHandle, in which case it is only enqueued into the plan.
 */

#include "backend/launch_types.hpp"
#include "core/types.hpp"

namespace PHOENIX::Compute::Device {

/**
 * @brief Backend-neutral device FFT.
 */
class FFT {
   public:
    /**
     * @brief Transform direction.
     */
    enum class Direction {
        forward, ///< forward transform.
        inverse, ///< inverse transform.
    };

    /**
     * @brief Virtual destructor.
     */
    virtual ~FFT() = default;

    /**
     * @brief In-place 1D transform over n complex samples.
     * @param[in,out] data [void*] Device buffer of `n` complex samples, transformed in place.
     * @param[in] n [Type::uint32] Number of complex samples.
     * @param[in] dir [Direction] Transform direction.
     */
    virtual void transform_1d( void* data, Type::uint32 n, Direction dir ) = 0;

    /**
     * @brief 2D transform over an n0 x n1 row-major buffer; in == out is in-place.
     * @param[in,out] in [void*] Device input buffer of `n0 * n1` complex samples.
     * @param[in,out] out [void*] Device output buffer of the same size; may equal `in`.
     * @param[in] n0 [Type::uint32] Extent of the slow (row) dimension.
     * @param[in] n1 [Type::uint32] Extent of the fast (column) dimension.
     * @param[in] dir [Direction] Transform direction.
     * @param[in] stream [StreamHandle] null for an eager, completed-on-return transform; the recorded-plan
     * stream to enqueue it into the plan instead.
     * @pre With a non-null @p stream the plan for this shape and buffer must already exist, see prepare_2d().
     */
    virtual void transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir,
                               StreamHandle stream = nullptr ) = 0;

    /**
     * @brief Creates and caches the plan a later transform_2d() of the same shape and buffer needs, without
     * transforming anything.
     * @param[in,out] in [void*] Device input buffer of `n0 * n1` complex samples.
     * @param[in,out] out [void*] Device output buffer of the same size; may equal `in`.
     * @param[in] n0 [Type::uint32] Extent of the slow (row) dimension.
     * @param[in] n1 [Type::uint32] Extent of the fast (column) dimension.
     * @note Plan creation allocates device memory, which is illegal while a plan records, so the
     * Dispatcher calls this in its prepare pass, before the recording opens.
     */
    virtual void prepare_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1 ) = 0;
};

}
