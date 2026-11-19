#pragma once

#include <string>
#include <utility>
#include <vector>

/**
 * @file device.hpp
 * @brief Backend-neutral device enumeration.
 *
 * Free functions keyed by backend name rather than a Dispatcher virtual: printCapabilities() runs
 * before any Solver or Dispatcher exists.
 */
namespace PHOENIX::Compute::Device {

/**
 * @brief One device as described by its backend.
 */
struct Info {
    std::string name;        ///< e.g. "NVIDIA GeForce RTX 3070 Ti"
    std::string description; ///< one-line summary for combo entries and tooltips

    std::vector<std::pair<std::string, std::string>> details; ///< Ordered label/value pairs for the run summary. @note Supplied by the backend, since what a backend can report differs: CUDA knows the memory clock and L2 size, Vulkan the API version and workgroup limits.
};

/**
 * @brief Number of devices the named backend reports, or 0 when it is unknown.
 * @param[in] backend [const std::string&] Backend name, e.g. `"cuda"` or `"vulkan"`.
 * @return [int] 0 for an unknown or uncompiled backend, or one whose loader is absent, which every
 * caller already reads as "none available".
 */
int count( const std::string& backend );

/**
 * @brief Device @p index as reported by @p backend.
 * The fallback name is a real string rather than an empty one because it reaches the run
 * summary's "Device Used:" line, where a blank would read as a formatting bug.
 * @param[in] backend [const std::string&] Backend name, e.g. `"cuda"` or `"vulkan"`.
 * @param[in] index [int] Device index within the backend.
 * @return [Info] A placeholder Info with empty details for an out-of-range index or unknown backend,
 * since this feeds display code where a missing device is a message, not a fault.
 */
Info info( const std::string& backend, int index );

/**
 * @brief The device the backend would actually run on, given the user's requested index.
 * @param[in] backend [const std::string&] Backend name, e.g. `"cuda"` or `"vulkan"`.
 * @param[in] hint_index [int] Device index requested by the user.
 * @return [int] -1 when none qualifies. CUDA honours the index directly; Vulkan applies its own
 * preference ranking and bufferDeviceAddress requirement, so the answer may differ from
 * @p hint_index.
 */
int selected( const std::string& backend, int hint_index );

/**
 * @brief Makes device @p hint_index current for the process, where the backend has such a notion.
 * @param[in] backend [const std::string&] Backend name, e.g. `"cuda"` or `"vulkan"`.
 * @param[in] hint_index [int] Device index requested by the user.
 * @note CUDA calls cudaSetDevice; Vulkan is a no-op because the context picks the same index when
 * it is created. Unknown or uncompiled backends do nothing.
 */
void select( const std::string& backend, int hint_index );

/**
 * @brief Binds the selected device to the calling thread, so that backend-driver calls work there.
 * @param[in] backend [const std::string&] Backend name, e.g. `"cuda"` or `"vulkan"`.
 * @param[in] hint_index [int] Device index, or a negative value for the backend's current device.
 * @note select() is per process and mostly just records a choice; this is the per-thread half.
 * CUDA's driver API (cuModuleLoadData, cuLaunchKernel, ...) only acts on the context that is
 * current on the calling thread, so every thread that compiles or launches — the solver thread,
 * the JIT compile workers and the GUI frame loop — calls this before its first device call.
 * Idempotent and cheap once a thread is bound, so a frame loop may call it every frame. Vulkan
 * and unknown backends are no-ops: their device is owned by the context, not by the thread.
 */
void bindCurrentThread( const std::string& backend, int hint_index );

}
