/**
 * @file device_vulkan.cpp
 * @brief Vulkan half of the device seam that reports and selects GPUs.
 *
 * A thin adapter over the cached enumeration: the report and the run both read the
 * same probe, so they cannot disagree about which device is in use.
 */

#include "compute/device_backends.hpp"

#ifdef PHOENIX_BACKEND_VULKAN

#include <string>

#include "backend/vulkan/vk_capabilities.hpp"

namespace PHOENIX::Compute::Device::Backends {

int vulkanCount() {
    return (int)VK::enumerateDevices().size();
}

Info vulkanInfo( int index ) {
    const auto& devices = VK::enumerateDevices();
    if ( index < 0 || index >= (int)devices.size() ) return { "Unknown", "", {} };
    const auto& d = devices[index];

    std::string precisions = "fp32";
    if ( d.shader_float64 ) precisions += " + fp64";
    if ( d.shader_float16 ) precisions += " + fp16";

    std::string description = d.type + ", Vulkan " + d.api_version + ", " + precisions;
    if ( !d.buffer_device_address ) description += ", NO bufferDeviceAddress (unusable)";

    Info out{ d.name, description, {} };
    out.details.emplace_back( "Device Type", d.type );
    out.details.emplace_back( "Vulkan API Version", d.api_version );
    out.details.emplace_back( "Driver Version", d.driver_version );
    out.details.emplace_back( "Supported Precision", precisions );
    out.details.emplace_back( "Max Workgroup Invocations", std::to_string( d.max_workgroup_invocations ) );
    return out;
}

int vulkanSelected( int hint_index ) {
    return VK::selectDevice( hint_index, {} );
}

void vulkanSelect( int hint_index ) {
    (void)hint_index;
}

void vulkanBindCurrentThread( int hint_index ) {
    (void)hint_index;
}

}

#endif
