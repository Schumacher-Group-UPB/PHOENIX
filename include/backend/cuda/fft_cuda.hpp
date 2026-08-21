#pragma once

#include <cufft.h>
#include <map>
#include <utility>

#include "compute/device/fft.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX {

// cuFFT backend of the device-FFT abstraction. Owns the plan cache: one cufft
// plan per shape, created lazily on first use and destroyed on destruction —
// the old solver_fft.cu leaked a single static plan. Transforms run on the
// default stream, matching the current SSFM / FFT-filter kernel streams.
//
// The plan TYPE follows the runtime device-precision ceiling (--precision):
// complex32 -> CUFFT_C2C, complex64 -> CUFFT_Z2Z. Complex has no fp16 in the
// DSL catalog, so a fp16 ceiling still uses C2C. One FFTCUDA serves a single
// solver with a fixed ceiling, so the shape-only plan keys stay unambiguous.
class FFTCUDA final : public Compute::Device::FFT {
   public:
    explicit FFTCUDA( DSL::PrecisionCeiling ceiling ) : ceiling_( ceiling ) {}
    ~FFTCUDA() override;

    void transform_1d( void* data, Type::uint32 n, Direction dir ) override;
    void transform_2d( void* in, void* out, Type::uint32 n0, Type::uint32 n1, Direction dir ) override;

   private:
    DSL::PrecisionCeiling ceiling_ = DSL::PrecisionCeiling::FP32;

    // Cached plan lookup; creates and caches the plan on first use for a shape.
    cufftHandle getPlan1D( int n );
    cufftHandle getPlan2D( int n0, int n1 );

    std::map<int, cufftHandle>          plans_1d_;
    std::map<std::pair<int, int>, cufftHandle> plans_2d_;
};

} // namespace PHOENIX
