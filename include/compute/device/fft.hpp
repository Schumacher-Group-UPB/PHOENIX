#pragma once

// Device-side FFT primitives (PHOENIX::Compute::Device::FFT).
//
// Backend-neutral abstraction over the device FFT library — cuFFT today, VkFFT
// with the Vulkan backend (B234 subplan 21). The concrete backend owns the plan
// cache (one plan per shape, reused across calls — never per call) and destroys
// its plans on destruction. Type::complex carries the build precision
// (fp32/fp64), mirroring Compute::Host::FFT. Transforms run on the default
// stream, matching every current device-FFT call site (SSFM, FFT filter).
//
// The GUI's spectral analysis keeps using Compute::Host::FFT for now; it will
// migrate to this interface when its displays move to the activated backend.

#include "cuda/typedef.cuh"

namespace PHOENIX::Compute::Device {

class FFT {
   public:
    enum class Direction { forward, inverse };

    virtual ~FFT() = default;

    // In-place 1D transform over n complex samples.
    virtual void transform_1d( Type::complex* data, Type::uint32 n, Direction dir ) = 0;

    // 2D transform over an n0 x n1 complex buffer (row-major);
    // in == out for an in-place transform.
    virtual void transform_2d( Type::complex* in, Type::complex* out, Type::uint32 n0, Type::uint32 n1, Direction dir ) = 0;
};

} // namespace PHOENIX::Compute::Device
