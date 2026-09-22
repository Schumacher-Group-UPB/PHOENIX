#pragma once

#include <string>
#include <utility>
#include <vector>

/**
 * @file device.hpp
 * @brief Backend-neutral device enumeration.
 *
 * The seam through which the GUI, the capability report and the run summary ask
 * a BACKEND what devices it sees and what the selected one is, without any of
 * them including a backend's headers.
 *
 * Why free functions keyed by backend NAME rather than a Dispatcher virtual:
 * both `--backend` and `--gpu` are restart-required, and `printCapabilities()`
 * runs before any Solver — and therefore any Dispatcher — exists. The answers
 * must be available with nothing constructed.
 *
 * Implementations: source/backend/device.cpp dispatches on the name to
 * source/backend/{cuda,vulkan}/device_*.cpp, compiled under the same
 * PHOENIX_BACKEND_* macros that gate BackendRegistry::all() and makeDispatcher().
 */
namespace PHOENIX::Compute::Device {

/** @brief One device as described by its backend. */
struct Info {
    std::string name;        ///< e.g. "NVIDIA GeForce RTX 3070 Ti"
    std::string description; ///< one-line summary for combo entries and tooltips

    /**
     * @brief Ordered label/value pairs for the run summary, e.g.
     * {"Peak Memory Bandwidth (GB/s)", "608"}. Supplied BY THE BACKEND rather
     * than being a fixed CUDA-shaped list, because what a backend can report
     * about its device differs: CUDA knows the memory clock and L2 size, Vulkan
     * knows the API version and workgroup limits, and neither should have to
     * fake the other's fields.
     */
    std::vector<std::pair<std::string, std::string>> details;
};

/**
 * @brief Number of devices `backend` can see. 0 for an unknown or uncompiled backend,
 * or a backend whose loader/driver is absent — which every caller already
 * treats as "none available", so no error path is needed.
 */
int count( const std::string& backend );

/**
 * @brief Device `index` as reported by `backend`. Out-of-range or unknown backend
 * yields a placeholder Info with an empty details list rather than throwing:
 * this feeds display code, where a missing device is a message, not a fault.
 */
Info info( const std::string& backend, int index );

/**
 * @brief The device the backend would actually run on, given the user's requested
 * index; -1 when none qualifies. CUDA honours the index directly; Vulkan
 * applies its own preference ranking (discrete > integrated > CPU) and its
 * bufferDeviceAddress requirement, so the answer may differ from `hint_index`.
 */
int selected( const std::string& backend, int hint_index );

/**
 * @brief Make device `hint_index` the current device for the process, if the backend
 * has such a notion. CUDA: cudaSetDevice(index). Vulkan: no-op — the device is
 * chosen when the VK context is created, from the same index. Unknown or
 * uncompiled backends do nothing. Called right before a Solver is created so
 * the backend's context lands on the user's `--gpu` selection.
 */
void select( const std::string& backend, int hint_index );

} // namespace PHOENIX::Compute::Device
