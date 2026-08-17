#pragma once

#include <cufft.h>
#include <map>
#include <utility>

#include "compute/device/fft.hpp"

namespace PHOENIX {

// cuFFT backend of the device-FFT abstraction (D-32, subplan 05). Owns the
// plan cache: one cufft plan per shape, created lazily on first use and
// destroyed on destruction — the old solver_fft.cu leaked a single static
// plan. Transforms run on the default stream, matching the current SSFM /
// FFT-filter kernel streams.
class FFTCUDA final : public Compute::Device::FFT {
   public:
    FFTCUDA() = default;
    ~FFTCUDA() override;

    void transform_1d( Type::complex* data, Type::uint32 n, Direction dir ) override;
    void transform_2d( Type::complex* in, Type::complex* out, Type::uint32 n0, Type::uint32 n1, Direction dir ) override;

   private:
    // Cached plan lookup; creates and caches the plan on first use for a shape.
    cufftHandle getPlan1D( int n );
    cufftHandle getPlan2D( int n0, int n1 );

    std::map<int, cufftHandle>          plans_1d_;
    std::map<std::pair<int, int>, cufftHandle> plans_2d_;
};

} // namespace PHOENIX
