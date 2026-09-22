#pragma once

/**
 * @file fft.hpp
 * @brief Device-side FFT primitives (PHOENIX::Compute::Device::FFT).
 *
 * Backend-neutral abstraction over the device FFT library — cuFFT on CUDA,
 * VkFFT on Vulkan. The concrete backend owns the plan cache (one plan per shape,
 * reused across calls — never per call) and destroys its plans on destruction.
 * Buffers are type-erased (void*): the device buffers' element type follows the
 * runtime device-precision ceiling, so the concrete backend reinterprets the
 * pointers by its stored precision. Transforms run on the default stream,
 * matching every device-FFT call site (SSFM, FFT filter).
 */

#include "core/types.hpp"

namespace PHOENIX::Compute::Device {

/** @brief Backend-neutral device FFT. */
class FFT {
   public:
    /** @brief Transform direction. */
    enum class Direction {
        forward, ///< forward transform.
        inverse, ///< inverse transform.
    };

    /** @brief Virtual destructor. */
    virtual ~FFT() = default;

    /** @brief In-place 1D transform over n complex samples. */
    virtual void transform_1d( void* data, Type::uint32 n, Direction dir ) = 0;

    /**
     * @brief 2D transform over an n0 x n1 complex buffer (row-major);
     * in == out for an in-place transform.
     */
    virtual void transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir ) = 0;
};

} // namespace PHOENIX::Compute::Device
