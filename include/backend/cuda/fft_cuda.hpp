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
 * One lazily created plan per shape, destroyed with the backend. Transforms run on the default
 * stream. The plan type follows the precision ceiling: complex32 maps to CUFFT_C2C and complex64
 * to CUFFT_Z2Z; an fp16 ceiling also uses C2C, since Complex has no fp16 DSL type.
 */
class FFTCUDA final : public Compute::Device::FFT {
   public:
    /**
     * @brief Selects the plan type from @p ceiling.
     * @param[in] ceiling [DSL::PrecisionCeiling] TODO
     */
    explicit FFTCUDA( DSL::PrecisionCeiling ceiling ) : ceiling_( ceiling ) {}
    /**
     * @brief Destroys every cached plan.
     */
    ~FFTCUDA() override;

    /**
     * @brief In-place 1-D transform of @p n elements.
     * @param[in,out] data [void*] TODO
     * @param[in] n [Type::uint32] TODO
     * @param[in] dir [Direction] TODO
     */
    void transform_1d( void* data, Type::uint32 n, Direction dir ) override;
    /**
     * @brief 2-D transform of an n0 x n1 grid from @p in to @p out.
     * @param[in,out] in [void*] TODO
     * @param[in,out] out [void*] TODO
     * @param[in] n0 [Type::uint32] TODO
     * @param[in] n1 [Type::uint32] TODO
     * @param[in] dir [Direction] TODO
     */
    void transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir ) override;

   private:
    DSL::PrecisionCeiling ceiling_ = DSL::PrecisionCeiling::FP32; ///< runtime precision ceiling

    /**
     * @brief Returns the cached 1-D plan of length @p n, creating it on first use.
     * @param[in] n [int] TODO
     * @return [cufftHandle] TODO
     */
    cufftHandle getPlan1D( int n );
    /**
     * @brief Returns the cached 2-D plan of shape n0 x n1, creating it on first use.
     * @param[in] n0 [int] TODO
     * @param[in] n1 [int] TODO
     * @return [cufftHandle] TODO
     */
    cufftHandle getPlan2D( int n0, int n1 );

    std::map<int, cufftHandle>          plans_1d_; ///< 1-D plans, keyed by length
    std::map<std::pair<int, int>, cufftHandle> plans_2d_; ///< 2-D plans, keyed by (n0, n1)
};

}
