#pragma once

#include "compute/device.hpp"

/**
 * @file device_backends.hpp
 * @brief Per-backend implementations of the Compute::Device queries.
 *
 * Internal to the device seam: only source/backend/device.cpp (which picks one)
 * and the backend .cpp files (which define them) include this. Consumers use
 * compute/device.hpp, which is why that header stays free of any per-backend
 * name. Each function here is defined in exactly one translation unit compiled
 * only when its PHOENIX_BACKEND_* macro is on, so an absent backend is a
 * link-time impossibility rather than a runtime branch.
 */
namespace PHOENIX::Compute::Device::Backends {

#ifdef PHOENIX_BACKEND_CUDA
/** @brief Number of CUDA devices visible to the process. */
int  cudaCount();
/** @brief Description of CUDA device @p index. */
Info cudaInfo( int index );
/** @brief The CUDA device index a run would actually use for @p hint_index. */
int  cudaSelected( int hint_index );
/** @brief Make CUDA device @p hint_index current (cudaSetDevice). */
void cudaSelect( int hint_index );
#endif

#ifdef PHOENIX_BACKEND_VULKAN
/** @brief Number of Vulkan devices visible to the process. */
int  vulkanCount();
/** @brief Description of Vulkan device @p index. */
Info vulkanInfo( int index );
/** @brief The Vulkan device index a run would actually use for @p hint_index. */
int  vulkanSelected( int hint_index );
/** @brief Record @p hint_index as the Vulkan device for the process. */
void vulkanSelect( int hint_index );
#endif

} // namespace PHOENIX::Compute::Device::Backends
