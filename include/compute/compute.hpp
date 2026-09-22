#pragma once

/**
 * @file compute.hpp
 * @brief Root of the backend-neutral compute interface.
 *
 * Hosts the host-side (FFTW-backed) primitives. Layout:
 *   compute/compute.hpp    this file — namespace root + capability tags
 *   compute/host/fft.hpp   PHOENIX::Compute::Host::FFT — host FFT primitives
 *   compute/device/...     device-side backends
 */
namespace PHOENIX::Compute {

/** @brief Capability tag used by the compute interface. */
enum class Precision {
    fp32, ///< single precision.
    fp64, ///< double precision.
};

/** @brief Host (CPU) execution primitives. */
namespace Host {

} // namespace Host

} // namespace PHOENIX::Compute
