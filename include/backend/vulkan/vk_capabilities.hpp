#pragma once

/**
 * @file vk_capabilities.hpp
 * @brief Vulkan device capabilities, expressed without any Vulkan type.
 *
 * Keeps vulkan.hpp and its VULKAN_HPP_* configuration macros out of ordinary host code that only
 * needs to ask what the machine's Vulkan devices can do.
 */

#include <string>
#include <vector>

namespace PHOENIX::VK {

/**
 * @brief What one physical device reports.
 * @note Only buffer_device_address is required by PHOENIX; the rest is informational or feeds a
 * precision decision. The name avoids the winspool.h DeviceCapabilities macro, which would mangle
 * the same symbol differently in translation units that include <windows.h>.
 */
struct DeviceInfo {
    unsigned int index = 0;     ///< position in vkEnumeratePhysicalDevices order
    std::string name;           ///< VkPhysicalDeviceProperties::deviceName
    std::string type;           ///< "discrete GPU", "integrated GPU", "CPU", ...
    std::string api_version;    ///< "1.4.328"
    std::string driver_version; ///< vendor-encoded, printed verbatim

    int preference = 0; ///< ranking weight: discrete > integrated > virtual > CPU/other

    bool buffer_device_address = false; ///< The one hard requirement. @note The halo kernels take a Ptr<Ptr<T>> parameter, which Slang lowers to an 8-byte buffer device address in a uniform; without a flat address space a subgrid pointer array cannot reach a shader.

    bool shader_float64 = false; ///< Probed, never required: the solver demotes precision instead of failing.
    bool shader_float16 = false; ///< whether the device reports shaderFloat16
    bool storage_16bit  = false; ///< whether 16-bit storage is available

    unsigned int max_workgroup_invocations = 0; ///< max invocations per workgroup

    unsigned int max_compute_shared_memory_size = 0; ///< fused-RK tile fit budget, in bytes
};

/**
 * @brief Every Vulkan device visible on this machine, in driver enumeration order.
 * The probe's instance is created and destroyed entirely inside this function so it
 * never coexists with a Context's instance: vulkan-hpp's dispatcher is process-global
 * and two live instances writing it produce faults that are hard to read. Every failure
 * here means "no usable Vulkan", which is normal for a CUDA-only run, so it yields an
 * empty list rather than an exception escaping into startup, and the dispatcher is left
 * on the loader-level entry points afterwards.
 * @return [const std::vector<DeviceInfo>&] Entries whose position is their DeviceInfo::index; empty when no loader, driver or
 * device is present, a normal state for a CUDA-only run. Probed once and cached.
 */
const std::vector<DeviceInfo>& enumerateDevices();

/**
 * @brief Index into enumerateDevices() of the device PHOENIX would run on, or -1 when none
 * qualifies.
 * Two passes, so a hint that matches nothing degrades to "best available" instead of
 * failing on a stale `--device` string. `bufferDeviceAddress` is filtered before any
 * ranking: without it the halo kernels cannot pass their per-subgrid pointer arrays.
 * @param[in] hint [const std::string&] Optional case-insensitive substring of the device name; a hint that matches nothing
 * is ignored rather than fatal.
 * @return [int] Enumeration index, or -1 when no device qualifies.
 */
int selectDevice( const std::string& hint = {} );

/**
 * @brief Resolves an explicit index first, then the name hint.
 * Otherwise @p name_hint decides, then the preference ranking. A stale index picks the best device rather
 * than aborting.
 * @param[in] index_hint [int] Wins when it names a usable, bufferDeviceAddress-capable device; negative for none.
 * @param[in] name_hint [const std::string&] Substring matched case-insensitively against device names; empty for none.
 * @return [int] Enumeration index, or -1 when nothing qualifies.
 * @note An index is only honoured when that device could actually run:
 *       `bufferDeviceAddress` is required, otherwise a confusing failure during device
 *       creation would replace the clear best-available fallback.
 */
int selectDevice( int index_hint, const std::string& name_hint );

/**
 * @brief Why double precision is unavailable for @p hint, or empty.
 * @param[in] hint [const std::string&] Name hint, or empty.
 * @return [std::string] An empty string when an fp64 run is fine, otherwise the reason to print before aborting.
 */
std::string refuseFp64Message( const std::string& hint = {} );

/**
 * @brief Why double precision is unavailable, or empty when it is.
 * The device is resolved exactly as the run resolves it, index included: checking the
 * preferred device while the run uses `--gpu 1` would let an fp64 request through on a
 * device that cannot execute it, turning a startup refusal into an obscure failure.
 * @param[in] index_hint [int] Enumeration index; negative for none.
 * @param[in] name_hint [const std::string&] Name hint, or empty.
 * @return [std::string] As above; startup uses this overload so the device the refusal inspects is the device
 * the run will create.
 */
std::string refuseFp64Message( int index_hint, const std::string& name_hint );

}
