#pragma once

#include "compute/device.hpp"

/**
 * @file device_backends.hpp
 * @brief Per-backend implementations of the Compute::Device queries.
 *
 * Internal to the device seam: each function is defined in one translation unit compiled only when
 * its PHOENIX_BACKEND_* macro is on, so an absent backend is a link-time impossibility.
 */
namespace PHOENIX::Compute::Device::Backends {

#ifdef PHOENIX_BACKEND_CUDA
/**
 * @brief Number of visible CUDA devices, or 0 when the runtime cannot be used.
 * The runtime is never touched unless it loaded: on a Windows binary with delay-loaded imports that
 * would turn enumeration into a load-time failure.
 * @return [int] Number of devices; 0 when none are usable.
 */
int  cudaCount();
/**
 * @brief Description and detail rows for one CUDA device.
 * The bandwidth row is the datasheet peak, not a measurement: the benchmark reports its own
 * measured-copy figure separately and labels it as such.
 * @param[in] index [int] Device index within the backend's enumeration.
 * @return [Info] Description and detail rows of the device.
 */
Info cudaInfo( int index );
/**
 * @brief The CUDA device index a run would actually use for @p hint_index.
 * @param[in] hint_index [int] Device index requested by the user.
 * @return [int] @p hint_index when it is in range, else 0, or -1 when there is no usable device.
 * @note CUDA honours the index verbatim: no capability can disqualify a device the way Vulkan's
 * bufferDeviceAddress can, so the fallback is device 0.
 */
int  cudaSelected( int hint_index );
/**
 * @brief Makes @p hint_index current; the --gpu validator has already clamped it.
 * @param[in] hint_index [int] Device index requested by the user.
 */
void cudaSelect( int hint_index );
/**
 * @brief Retains the device's primary context and makes it current on the calling thread.
 * @param[in] hint_index [int] Device index, or a negative value for the runtime's current device.
 * @note The retain is what keeps the context alive independently of the thread that created it;
 * see backend/cuda/primary_context.hpp.
 */
void cudaBindCurrentThread( int hint_index );
#endif

#ifdef PHOENIX_BACKEND_VULKAN
/**
 * @brief Number of Vulkan devices visible to the process.
 * @return [int] Number of devices; 0 when none are usable.
 */
int  vulkanCount();
/**
 * @brief Builds the capability report entry for one enumerated Vulkan device.
 * The description is reused verbatim as the combo tooltip and as the capability
 * report's one-liner, so it keeps the device class, the precision set and the
 * buffer-device-address verdict that decides whether the device is usable at all.
 * @param[in] index [int] Device index within the backend's enumeration.
 * @return [Info] Description and detail rows of the device.
 */
Info vulkanInfo( int index );
/**
 * @brief The Vulkan device index a run would actually use for @p hint_index.
 * @param[in] hint_index [int] Preferred device index from the command line.
 * @return [int] Number of devices; 0 when none are usable.
 */
int  vulkanSelected( int hint_index );
/**
 * @brief No-op; the Vulkan context selects its device when it is created.
 * @param[in] hint_index [int] Device index requested by the user.
 */
void vulkanSelect( int hint_index );
/**
 * @brief No-op; a Vulkan device belongs to its context, not to the calling thread.
 * @param[in] hint_index [int] Device index requested by the user.
 */
void vulkanBindCurrentThread( int hint_index );
#endif

}
