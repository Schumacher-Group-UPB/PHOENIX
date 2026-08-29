#pragma once

#include "compute/device.hpp"

// Per-backend implementations of the Compute::Device queries.
//
// Internal to the device seam: only source/backend/device.cpp (which picks one)
// and the backend .cpp files (which define them) include this. Consumers use
// compute/device.hpp, which is why that header stays free of any per-backend
// name. Each function here is defined in exactly one translation unit that is
// only compiled when its PHOENIX_BACKEND_* macro is on, so an absent backend is
// a link-time impossibility rather than a runtime branch.
namespace PHOENIX::Compute::Device::Backends {

#ifdef PHOENIX_BACKEND_CUDA
int  cudaCount();
Info cudaInfo( int index );
int  cudaSelected( int hint_index );
void cudaSelect( int hint_index );
#endif

#ifdef PHOENIX_BACKEND_VULKAN
int  vulkanCount();
Info vulkanInfo( int index );
int  vulkanSelected( int hint_index );
void vulkanSelect( int hint_index );
#endif

} // namespace PHOENIX::Compute::Device::Backends
