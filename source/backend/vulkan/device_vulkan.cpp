// Vulkan half of the device seam (include/compute/device.hpp).
//
// A thin adapter, on purpose: VK::enumerateDevices() already probes and caches
// exactly what this seam needs, and VK::selectDevice() already encodes which
// device the run would pick. Re-deriving either here would let the report and
// the run disagree — the one failure mode a device report must not have.
//
// Note this file includes no Vulkan headers at all: vk_capabilities.hpp is
// deliberately expressed in std types only.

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

    // The description doubles as the combo tooltip and as the capability
    // report's one-liner, so it carries what decides whether a device is usable
    // at all: its class, and whether it can express buffer device addresses. It
    // also carries the precision support, because the registry entry for Vulkan
    // claims fp64 (the Slang -> SPIR-V path emits it) while whether THIS device
    // can run it is a per-device fact only this probe knows (D-5/D-39).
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

// No-op: the Vulkan context selects its device when it is created (from the
// same --gpu index), so there is nothing to make "current" up front.
void vulkanSelect( int hint_index ) {
    (void)hint_index;
}

} // namespace PHOENIX::Compute::Device::Backends

#endif // PHOENIX_BACKEND_VULKAN
