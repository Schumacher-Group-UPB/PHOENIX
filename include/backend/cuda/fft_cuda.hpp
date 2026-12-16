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
 * One lazily created plan per shape, destroyed with the backend. An eager transform runs on the
 * default stream; a transform handed the plan stream is captured into the graph, which is legal
 * because a cuFFT plan owns its work area from creation on. The plan type follows the precision ceiling: complex32 maps to CUFFT_C2C and complex64
 * to CUFFT_Z2Z; an fp16 ceiling also uses C2C, since Complex has no fp16 DSL type.
 */
class FFTCUDA final : public Compute::Device::FFT {
   public:
    /**
     * @brief Selects the plan type from @p ceiling.
     * @param[in] ceiling [DSL::PrecisionCeiling] Precision ceiling selecting single- or double-precision cuFFT plans.
     */
    explicit FFTCUDA( DSL::PrecisionCeiling ceiling ) : ceiling_( ceiling ) {}
    /**
     * @brief Destroys every cached plan.
     */
    ~FFTCUDA() override;

    /**
     * @brief In-place 1-D transform of @p n elements.
     * @param[in,out] data [void*] Device buffer of @p n complex samples, transformed in place.
     * @param[in] n [Type::uint32] Number of complex samples.
     * @param[in] dir [Direction] Transform direction.
     */
    void transform_1d( void* data, Type::uint32 n, Direction dir ) override;
    /**
     * @brief 2-D transform of an n0 x n1 grid from @p in to @p out.
     * @param[in,out] in [void*] Device input buffer of n0 * n1 complex samples.
     * @param[in,out] out [void*] Device output buffer of the same size; may equal @p in.
     * @param[in] n0 [Type::uint32] Extent of the slow (row) dimension.
     * @param[in] n1 [Type::uint32] Extent of the fast (column) dimension.
     * @param[in] dir [Direction] Transform direction.
     * @param[in] stream [StreamHandle] A cudaStream_t, or null for the default stream.
     */
    void transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir,
                       StreamHandle stream = nullptr ) override;
    /**
     * @brief Creates the 2-D plan of shape n0 x n1 ahead of a capture.
     * @param[in,out] in [void*] Unused: cuFFT plans are not tied to a buffer.
     * @param[in,out] out [void*] Unused.
     * @param[in] n0 [Type::uint32] Extent of the slow (row) dimension.
     * @param[in] n1 [Type::uint32] Extent of the fast (column) dimension.
     */
    void prepare_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1 ) override;

   private:
    DSL::PrecisionCeiling ceiling_ = DSL::PrecisionCeiling::FP32; ///< runtime precision ceiling

    /**
     * @brief Returns the cached 1-D plan of length @p n, creating it on first use.
     * @param[in] n [int] Transform length in samples.
     * @return [cufftHandle] Cached plan handle.
     */
    cufftHandle getPlan1D( int n );
    /**
     * @brief Returns the cached 2-D plan of shape n0 x n1, creating it on first use.
     * @param[in] n0 [int] Extent of the slow (row) dimension.
     * @param[in] n1 [int] Extent of the fast (column) dimension.
     * @return [cufftHandle] Cached plan handle.
     */
    cufftHandle getPlan2D( int n0, int n1 );

    std::map<int, cufftHandle>          plans_1d_; ///< 1-D plans, keyed by length
    std::map<std::pair<int, int>, cufftHandle> plans_2d_; ///< 2-D plans, keyed by (n0, n1)
};

}
