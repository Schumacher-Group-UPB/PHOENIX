#pragma once

// Host-side RNG noise primitives (PHOENIX::Compute::Host::RNG).
//
// The single generator behind the GUI envelope noise (uniform/gaussian/
// correlated overlays) and the random initial-state init. It uses the same
// Philox core as the device RNG (include/kernel/philox.cuh), so "noise" means
// the same generator everywhere and a seed reproducibly produces the same field
// on every platform — no std::mt19937 in the GUI anymore.
//
// Mirrors the former PHOENIX::Noise free functions (which this replaces):
// one-shot fills keyed by an explicit seed. All fills ACCUMULATE into buf
// (buf[i] += noise), matching the old call sites.

#include <cstddef>
#include "cuda/typedef.cuh"

namespace PHOENIX::Compute::Host {

class RNG {
   public:
    // Uniform white noise in [-amplitude, +amplitude] on each channel.
    void fillUniform( Type::complex* buf, size_t N, Type::real amplitude, Type::uint32 seed );
    void fillUniform( Type::real* buf, size_t N, Type::real amplitude, Type::uint32 seed );

    // Gaussian (normal) white noise with std-dev = amplitude.
    void fillGaussian( Type::complex* buf, size_t N, Type::real amplitude, Type::uint32 seed );
    void fillGaussian( Type::real* buf, size_t N, Type::real amplitude, Type::uint32 seed );

    // Spatially correlated Gaussian noise: white noise convolved with a 2-D
    // separable Gaussian of width correlation_length (same units as dx/dy),
    // rescaled so its RMS equals amplitude.
    void fillCorrelated( Type::complex* buf, size_t N_c, size_t N_r, Type::real amplitude, Type::uint32 seed,
                         Type::real correlation_length, Type::real dx, Type::real dy );
    void fillCorrelated( Type::real* buf, size_t N_c, size_t N_r, Type::real amplitude, Type::uint32 seed,
                         Type::real correlation_length, Type::real dx, Type::real dy );
};

} // namespace PHOENIX::Compute::Host
