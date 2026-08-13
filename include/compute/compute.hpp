#pragma once

// PHOENIX compute-backend abstraction root.
//
// This namespace is the future home of the backend-neutral compute interface
// (matrices, parameters, kernel objects, execution plans, transfers).
// Until that lands, this tree hosts the host-side (FFTW-backed) primitives
// that previously lived inline in the solver and the GUI. Device-side CUDA
// code keeps calling its APIs directly for now.
//
// Layout:
//   compute/compute.hpp    this file — namespace root + capability tags
//   compute/host/fft.hpp   PHOENIX::Compute::Host::FFT — host FFT primitives
//   compute/host/...       (more host backends land with B234)
//   compute/device/...     (CUDA/Vulkan backends land with B234)
namespace PHOENIX::Compute {

// Capability tags used by the interface; extended as backends land.
enum class Precision { fp32, fp64 };

// Host (CPU) execution primitives.
namespace Host {

} // namespace Host

} // namespace PHOENIX::Compute
