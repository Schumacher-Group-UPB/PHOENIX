#pragma once

/**
 * @file fft_cuda.hpp
 * @brief cuFFT backend of the device-FFT abstraction.
 */

#include <cufft.h>
#include <map>
#include <utility>

#include "compute/device/fft.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX {

/**
 * @brief cuFFT backend of the device-FFT abstraction.
 *
 * Owns the plan cache: one cufft plan per shape, created lazily on first use and
 * destroyed on destruction. Transforms run on the default stream, matching the
 * SSFM / FFT-filter kernel streams.
 *
 * The plan TYPE follows the runtime device-precision ceiling (--precision):
 * complex32 -> CUFFT_C2C, complex64 -> CUFFT_Z2Z. Complex has no fp16 in the
 * DSL catalog, so a fp16 ceiling still uses C2C. One FFTCUDA serves a single
 * solver with a fixed ceiling, so the shape-only plan keys stay unambiguous.
 */
class FFTCUDA final : public Compute::Device::FFT {
   public:
    /**
     * @brief Construct the cuFFT backend.
     * @param ceiling  the runtime device-precision ceiling; selects the plan type.
     */
    explicit FFTCUDA( DSL::PrecisionCeiling ceiling ) : ceiling_( ceiling ) {}
    /**
     * @brief Virtual destructor; destroys every cached plan.
     */
    ~FFTCUDA() override;

    /**
     * @brief In-place 1-D transform of `n` elements.
     */
    void transform_1d( void* data, Type::uint32 n, Direction dir ) override;
    /**
     * @brief 2-D transform of an n0 x n1 grid from `in` to `out`.
     */
    void transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir ) override;

   private:
    DSL::PrecisionCeiling ceiling_ = DSL::PrecisionCeiling::FP32; ///< runtime precision ceiling

    /**
     * @brief Cached 1-D plan lookup; creates and caches the plan on first use for a shape.
     */
    cufftHandle getPlan1D( int n );
    /**
     * @brief Cached 2-D plan lookup; creates and caches the plan on first use for a shape.
     */
    cufftHandle getPlan2D( int n0, int n1 );

    std::map<int, cufftHandle>          plans_1d_; ///< 1-D plans, keyed by length
    std::map<std::pair<int, int>, cufftHandle> plans_2d_; ///< 2-D plans, keyed by (n0, n1)
};

} // namespace PHOENIX
