#pragma once

// Vulkan device capabilities, expressed WITHOUT any Vulkan type.
//
// This is the seam that lets ordinary host code (the startup capability report,
// the fp64 refusal in system_initialization) ask what the machine's Vulkan
// devices can do without including vulkan.hpp — which would force the
// VULKAN_HPP_* configuration macros onto translation units that have no
// business carrying them. The implementation lives in
// source/backend/vulkan/vk_context.cpp, next to the code that consumes the same
// answers when it actually creates the device.

#include <string>
#include <vector>

namespace PHOENIX::VK {

// What one physical device reports. Everything here is a PROBE result: only
// `buffer_device_address` is actually required by PHOENIX (see selectDevice),
// the rest is informational or feeds a precision decision.
//
// Not named `DeviceCapabilities`: winspool.h (pulled in by <windows.h>) defines
// `DeviceCapabilities` as a macro expanding to `DeviceCapabilitiesA`, so that
// name mangles DIFFERENTLY in translation units that see the Windows headers
// (system_print_output.cpp) than in those that do not — an unresolved-external
// at link time with an `...A` suffix in the mangled name is the giveaway.
struct DeviceInfo {
    unsigned int index = 0;     // position in vkEnumeratePhysicalDevices order
    std::string name;           // VkPhysicalDeviceProperties::deviceName
    std::string type;           // "discrete GPU", "integrated GPU", "CPU", ...
    std::string api_version;    // "1.4.328"
    std::string driver_version; // vendor-encoded, printed verbatim

    // Ranking weight derived from the device type: discrete > integrated >
    // virtual > CPU/other. A software rasterizer (llvmpipe/lavapipe) is usable
    // but scores lowest, so it is only ever chosen when it is the only device
    // or the user asked for it by name.
    int preference = 0;

    // The one hard requirement. The halo kernels take a Ptr<Ptr<T>> parameter,
    // which Slang lowers to an 8-byte buffer device address in a uniform — with
    // no flat address space there is no way to hand a subgrid pointer array to
    // a shader. Measured on the emitted SPIR-V, not assumed.
    bool buffer_device_address = false;

    // Probed, never required: the solver demotes precision instead of failing,
    // except for an explicit fp64 ceiling (see refuseFp64Message).
    bool shader_float64 = false;
    bool shader_float16 = false;
    bool storage_16bit  = false;

    unsigned int max_workgroup_invocations = 0;
};

// Every Vulkan device visible on this machine, in driver enumeration order (so
// an entry's position IS its DeviceInfo::index). Empty when no
// loader, no driver or no device is present — a machine without Vulkan is a
// normal state for a CUDA-only run, so this never throws and never prints.
// The result is probed once and cached (creating a throwaway instance per call
// would make the startup report measurably slower).
const std::vector<DeviceInfo>& enumerateDevices();

// Index into enumerateDevices() of the device PHOENIX would run on, or -1 when
// none qualifies. `hint` is an optional case-insensitive substring of the
// device name; when it matches nothing the hint is ignored rather than fatal,
// so a stale hint degrades to "best available".
//
// Shared by the context (which creates the device) and by the refusal /
// reporting paths (which must name the SAME device the run would use).
int selectDevice( const std::string& hint = {} );

// Index-first selection, used by `--gpu N`. `index_hint` wins when it names a
// USABLE device (in range and bufferDeviceAddress-capable); otherwise the name
// hint decides, and failing that the preference ranking does. Same
// degrade-never-fail policy as the overload above: a stale index picks the best
// device rather than aborting the run.
//
// This exists so the picker, the capability report and the context that
// actually creates the device all resolve `--gpu` identically — a report that
// named a different device than the run used would be worse than no report.
int selectDevice( int index_hint, const std::string& name_hint );

// The fp64 refusal (decisions D-5/D-39): returns an empty string when an fp64
// run is fine, otherwise the reason to print before aborting. Returning the
// message instead of printing it keeps this free of the CLI output layer.
std::string refuseFp64Message( const std::string& hint = {} );

// Same refusal, resolved with `--gpu N` honoured (see the selectDevice overload
// above). Startup uses THIS one: the device the refusal inspects has to be the
// device the run will create, or an fp64 request on an index-selected device
// without shaderFloat64 slips past the clear error and fails later instead.
std::string refuseFp64Message( int index_hint, const std::string& name_hint );

} // namespace PHOENIX::VK
