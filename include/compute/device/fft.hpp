#pragma once

/**
 * @file fft.hpp
 * @brief Device-side FFT primitives.
 *
 * The concrete backend owns the plan cache, one plan per shape reused across calls, and destroys
 * its plans itself. Buffers are type-erased: the backend reinterprets them by its stored precision
 * ceiling. Transforms run on the default stream.
 */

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
     */
    virtual void transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir ) = 0;
};

}
