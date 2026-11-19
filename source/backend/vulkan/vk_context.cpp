/**
 * @file vk_context.cpp
 * @brief Vulkan device ownership and the host-compiler-only capability probe.
 *
 * Nothing here may be pulled into an nvcc translation unit; the nvcc side reaches the
 * backend only through the header-only dispatcher_vulkan.hpp.
 */

#include "backend/vulkan/vk_common.hpp"

/**
 * @brief vulkan-hpp's dynamic dispatcher storage, required once per binary.
 */
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

#include "backend/vulkan/vk_context.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <iostream>
#include <stdexcept>

#include "misc/print.hpp"
#include "misc/string_util.hpp"

namespace PHOENIX::VK {

namespace {

/**
 * @brief Opens the loader and seeds vulkan-hpp's dispatcher, once per process.
 * volk's entry-point table and vulkan-hpp's default dispatcher are seeded from the
 * same `vkGetInstanceProcAddr` so the two cannot disagree about the loader. Both are
 * process-global, hence the function-local static.
 * @return [bool] false when no Vulkan loader is present.
 */
bool initLoader() {
    static const bool ok = [] {
        if ( volkInitialize() != VK_SUCCESS ) return false;
        VULKAN_HPP_DEFAULT_DISPATCHER.init( vkGetInstanceProcAddr );
        return true;
    }();
    return ok;
}

/**
 * @brief Formats a packed Vulkan version as `major.minor.patch`.
 * @param[in] v [uint32_t] Packed version from VK_MAKE_API_VERSION or the device properties.
 * @return [std::string] Version text.
 */
std::string versionString( uint32_t v ) {
    return std::to_string( VK_API_VERSION_MAJOR( v ) ) + "." + std::to_string( VK_API_VERSION_MINOR( v ) ) + "." + std::to_string( VK_API_VERSION_PATCH( v ) );
}

/**
 * @brief Ranking used to pick the best device.
 * @param[in] type [vk::PhysicalDeviceType] Physical device type.
 * @return [int] Rank, higher is preferred: discrete 4, integrated 3, virtual 2, CPU 1, other 0.
 * @note A software rasterizer reports `eCpu` and is kept in the list because it runs
 *       correctness cases, but it ranks below every real device.
 */
int preferenceFor( vk::PhysicalDeviceType type ) {
    switch ( type ) {
        case vk::PhysicalDeviceType::eDiscreteGpu: return 4;
        case vk::PhysicalDeviceType::eIntegratedGpu: return 3;
        case vk::PhysicalDeviceType::eVirtualGpu: return 2;
        case vk::PhysicalDeviceType::eCpu: return 1;
        default: return 0;
    }
}

/**
 * @brief Human-readable name of a physical device type.
 * @param[in] type [vk::PhysicalDeviceType] Physical device type.
 * @return [const char*] Static type name.
 */
const char* typeName( vk::PhysicalDeviceType type ) {
    switch ( type ) {
        case vk::PhysicalDeviceType::eDiscreteGpu: return "discrete GPU";
        case vk::PhysicalDeviceType::eIntegratedGpu: return "integrated GPU";
        case vk::PhysicalDeviceType::eVirtualGpu: return "virtual GPU";
        case vk::PhysicalDeviceType::eCpu: return "CPU (software)";
        default: return "other";
    }
}

/**
 * @brief Case-insensitive substring test; an empty @p needle always matches.
 * @param[in] haystack [const std::string&] Text searched.
 * @param[in] needle [const std::string&] Substring to find, matched ignoring case.
 * @return [bool] true when @p needle occurs in @p haystack.
 */
bool containsInsensitive( const std::string& haystack, const std::string& needle ) {
    if ( needle.empty() ) return true;
    return Str::toLower( haystack ).find( Str::toLower( needle ) ) != std::string::npos;
}

/**
 * @brief Reads one physical device's capabilities.
 * Feature chains beyond Vulkan 1.0 are queried only when the device advertises the
 * matching core version: asking a 1.1 driver for `VkPhysicalDeviceVulkan12Features` is
 * undefined behaviour, not a graceful "all false".
 * @param[in] device [const vk::raii::PhysicalDevice&] Physical device to probe.
 * @param[in] index [unsigned int] Position of @p device in the enumeration, recorded for later selection.
 * @return [DeviceInfo] Name, limits and feature flags of the device.
 */
DeviceInfo probe( const vk::raii::PhysicalDevice& device, unsigned int index ) {
    DeviceInfo caps;
    const auto properties = device.getProperties();

    caps.index                      = index;
    caps.name                       = std::string( properties.deviceName.data() );
    caps.type                       = typeName( properties.deviceType );
    caps.preference                 = preferenceFor( properties.deviceType );
    caps.api_version                = versionString( properties.apiVersion );
    caps.driver_version             = versionString( properties.driverVersion );
    caps.max_workgroup_invocations  = properties.limits.maxComputeWorkGroupInvocations;
    caps.max_compute_shared_memory_size = properties.limits.maxComputeSharedMemorySize;

    caps.shader_float64 = device.getFeatures().shaderFloat64 == VK_TRUE;

    if ( properties.apiVersion >= VK_API_VERSION_1_2 ) {
        const auto chain = device.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan11Features, vk::PhysicalDeviceVulkan12Features>();
        const auto& v11 = chain.get<vk::PhysicalDeviceVulkan11Features>();
        const auto& v12 = chain.get<vk::PhysicalDeviceVulkan12Features>();
        caps.buffer_device_address = v12.bufferDeviceAddress == VK_TRUE;
        caps.shader_float16        = v12.shaderFloat16 == VK_TRUE;
        caps.storage_16bit         = v11.storageBuffer16BitAccess == VK_TRUE;
    }

    return caps;
}

/**
 * @brief Filters @p wanted down to the extensions the loader actually offers.
 * @param[in] wanted [const std::vector<const char*>&] Extension names the caller would like.
 * @param[in] have [const std::vector<vk::ExtensionProperties>&] Extensions reported by the loader.
 * @return [std::vector<const char*>] The subset of @p wanted that @p have contains.
 * @note Everything optional goes through here, so a machine without the validation
 *       layer still runs.
 */
std::vector<const char*> availableFrom( const std::vector<const char*>& wanted, const std::vector<vk::ExtensionProperties>& have ) {
    std::vector<const char*> result;
    for ( const char* w : wanted )
        for ( const auto& h : have )
            if ( std::strcmp( w, h.extensionName ) == 0 ) {
                result.push_back( w );
                break;
            }
    return result;
}

/**
 * @brief True when @p name appears in @p have.
 * @param[in] name [const char*] Layer name.
 * @param[in] have [const std::vector<vk::LayerProperties>&] Layers reported by the loader.
 * @return [bool] true when the layer is available.
 */
bool layerAvailable( const char* name, const std::vector<vk::LayerProperties>& have ) {
    for ( const auto& l : have )
        if ( std::strcmp( name, l.layerName ) == 0 ) return true;
    return false;
}

#ifndef NDEBUG
/**
 * @brief Routes validation messages into the debug print stream.
 * @param[in] data [const vk::DebugUtilsMessengerCallbackDataEXT*] Message payload; may be null.
 * @return [VkBool32] VK_FALSE, so the triggering call is not aborted.
 */
VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback( vk::DebugUtilsMessageSeverityFlagBitsEXT, vk::DebugUtilsMessageTypeFlagsEXT,
                                              const vk::DebugUtilsMessengerCallbackDataEXT* data, void* ) {
    PHOENIX::print::debug( std::string( "[vulkan] " ) + ( data && data->pMessage ? data->pMessage : "" ) );
    return VK_FALSE;
}
#endif

/**
 * @brief Application identity handed to every instance this backend creates.
 * @return [vk::ApplicationInfo] Application and engine identity, requesting Vulkan 1.3.
 */
vk::ApplicationInfo applicationInfo() {
    return vk::ApplicationInfo{
        .pApplicationName = "PHOENIX",
        .applicationVersion = VK_MAKE_API_VERSION( 0, 1, 0, 0 ),
        .pEngineName = "PHOENIX",
        .engineVersion = VK_MAKE_API_VERSION( 0, 1, 0, 0 ),
        .apiVersion = VK_API_VERSION_1_3,
    };
}

}

const std::vector<DeviceInfo>& enumerateDevices() {
    static const std::vector<DeviceInfo> devices = []() -> std::vector<DeviceInfo> {
        std::vector<DeviceInfo> result;
        if ( !initLoader() ) return result;

        try {
            vk::raii::Context loader( vkGetInstanceProcAddr );
            const auto app_info = applicationInfo();
            const vk::InstanceCreateInfo create_info{ .pApplicationInfo = &app_info };
            vk::raii::Instance instance( loader, create_info );
            VULKAN_HPP_DEFAULT_DISPATCHER.init( *instance );

            const vk::raii::PhysicalDevices physical_devices( instance );
            for ( unsigned int i = 0; i < physical_devices.size(); i++ )
                result.push_back( probe( physical_devices[i], i ) );
        } catch ( const std::exception& ) {
            result.clear();
        }

        VULKAN_HPP_DEFAULT_DISPATCHER.init( vkGetInstanceProcAddr );
        return result;
    }();
    return devices;
}

int selectDevice( const std::string& hint ) {
    const auto& devices = enumerateDevices();

    for ( bool honour_hint : { true, false } ) {
        if ( honour_hint && hint.empty() ) continue;
        int best = -1;
        for ( const auto& d : devices ) {
            if ( !d.buffer_device_address ) continue;
            if ( honour_hint && !containsInsensitive( d.name, hint ) ) continue;
            if ( best < 0 || d.preference > devices[best].preference ) best = (int)d.index;
        }
        if ( best >= 0 ) return best;
    }
    return -1;
}

int selectDevice( int index_hint, const std::string& name_hint ) {
    const auto& devices = enumerateDevices();
    if ( index_hint >= 0 && index_hint < (int)devices.size() && devices[index_hint].buffer_device_address )
        return index_hint;
    return selectDevice( name_hint );
}

std::string refuseFp64Message( int index_hint, const std::string& name_hint ) {
    const int index = selectDevice( index_hint, name_hint );
    if ( index < 0 ) return {};
    const auto& device = enumerateDevices()[index];
    if ( device.shader_float64 ) return {};
    return "Vulkan device '" + device.name + "' does not support double precision (shaderFloat64).";
}

std::string refuseFp64Message( const std::string& hint ) {
    return refuseFp64Message( -1, hint );
}

namespace {

/**
 * @brief Resolves the device the run will use, before any Context object exists.
 * @param[in] create_info [const ContextCreateInfo&] Device selection hints.
 * @throws std::runtime_error when no Vulkan device exists or none supports bufferDeviceAddress.
 * @return [DeviceInfo] Capabilities of the selected device.
 * @note Shares selectDevice with the refusal and report paths, so the message and the
 *       run can never name different devices.
 */
DeviceInfo resolveDevice( const ContextCreateInfo& create_info ) {
    const auto& devices = enumerateDevices();
    if ( devices.empty() )
        throw std::runtime_error( "Vulkan backend: no Vulkan device found. Install a GPU driver with Vulkan support, or run with --backend cuda." );

    const int index = selectDevice( create_info.device_index, create_info.device_hint );
    if ( index < 0 ) {
        std::string names;
        for ( const auto& d : devices ) names += ( names.empty() ? "" : ", " ) + d.name;
        throw std::runtime_error( "Vulkan backend: no device supports bufferDeviceAddress, which PHOENIX requires (the halo kernels pass "
                                  "per-subgrid pointer arrays as buffer device addresses). Devices found: " +
                                  names );
    }
    return devices[index];
}

}

Context::Context( const ContextCreateInfo& create_info )
    : capabilities_( resolveDevice( create_info ) ),
      loader_( vkGetInstanceProcAddr ),
      instance_( createInstance( create_info ) ),
      physical_device_( pickPhysicalDevice( create_info ) ),
      device_( createDevice() ),
      compute_queue_( device_, compute_queue_family_, 0 ),
      command_pool_( createCommandPool() ),
      allocator_( createAllocator() ) {
    createDebugMessenger();
}

Context::~Context() {
    if ( placeholder_buffer_ ) {
        allocator_.destroyBuffer( placeholder_buffer_, placeholder_allocation_ );
        placeholder_buffer_ = nullptr;
    }
    if ( allocator_ ) {
        allocator_.destroy();
        allocator_ = nullptr;
    }
}

vk::raii::Instance Context::createInstance( const ContextCreateInfo& create_info ) {
    const auto app_info = applicationInfo();

    std::vector<const char*> extensions;
    std::vector<const char*> layers;

#ifndef NDEBUG
    if ( create_info.enable_validation ) {
        extensions = availableFrom( { VK_EXT_DEBUG_UTILS_EXTENSION_NAME }, vk::enumerateInstanceExtensionProperties() );
        if ( layerAvailable( "VK_LAYER_KHRONOS_validation", vk::enumerateInstanceLayerProperties() ) )
            layers.push_back( "VK_LAYER_KHRONOS_validation" );
    }
#else
    (void)create_info;
#endif

    const vk::InstanceCreateInfo instance_info{
        .pApplicationInfo = &app_info,
        .enabledLayerCount = (uint32_t)layers.size(),
        .ppEnabledLayerNames = layers.data(),
        .enabledExtensionCount = (uint32_t)extensions.size(),
        .ppEnabledExtensionNames = extensions.data(),
    };

    debug_utils_enabled_ = !extensions.empty();

    vk::raii::Instance instance( loader_, instance_info );
    VULKAN_HPP_DEFAULT_DISPATCHER.init( *instance );
    volkLoadInstance( *instance );
    return instance;
}

void Context::createDebugMessenger() {
#ifndef NDEBUG
    if ( !debug_utils_enabled_ ) return;
    const vk::DebugUtilsMessengerCreateInfoEXT messenger_info{
        .messageSeverity = vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning | vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
        .messageType = vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral | vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation |
                       vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance,
        .pfnUserCallback = debugCallback,
    };
    debug_messenger_ = vk::raii::DebugUtilsMessengerEXT( instance_, messenger_info );
#endif
}

vk::raii::PhysicalDevice Context::pickPhysicalDevice( const ContextCreateInfo& ) {
    vk::raii::PhysicalDevices physical_devices( instance_ );
    if ( capabilities_.index >= physical_devices.size() )
        throw std::runtime_error( "Vulkan backend: the device set changed between capability probe and device creation." );
    return physical_devices[capabilities_.index];
}

vk::raii::Device Context::createDevice() {
    const auto families = physical_device_.getQueueFamilyProperties();
    bool found = false;
    for ( uint32_t i = 0; i < families.size(); i++ ) {
        if ( families[i].queueFlags & vk::QueueFlagBits::eCompute ) {
            compute_queue_family_ = i;
            found = true;
            break;
        }
    }
    if ( !found ) throw std::runtime_error( "Vulkan backend: device '" + capabilities_.name + "' exposes no compute queue family." );

    const float priority = 1.0f;
    const vk::DeviceQueueCreateInfo queue_info{
        .queueFamilyIndex = compute_queue_family_,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };

    vk::PhysicalDeviceFeatures features10{};
    features10.shaderFloat64 = capabilities_.shader_float64 ? VK_TRUE : VK_FALSE;

    vk::PhysicalDeviceVulkan11Features features11{};
    features11.storageBuffer16BitAccess = capabilities_.storage_16bit ? VK_TRUE : VK_FALSE;

    vk::PhysicalDeviceVulkan12Features features12{};
    features12.bufferDeviceAddress = VK_TRUE;
    features12.shaderFloat16 = capabilities_.shader_float16 ? VK_TRUE : VK_FALSE;

    vk::PhysicalDeviceVulkan13Features features13{};
    features13.synchronization2 = VK_TRUE;

    features11.pNext = &features12;
    features12.pNext = &features13;

    const vk::DeviceCreateInfo device_info{
        .pNext = &features11,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_info,
        .pEnabledFeatures = &features10,
    };
    vk::raii::Device device( physical_device_, device_info );
    VULKAN_HPP_DEFAULT_DISPATCHER.init( *device );
    volkLoadDevice( *device );
    return device;
}

vk::raii::CommandPool Context::createCommandPool() {
    const vk::CommandPoolCreateInfo pool_info{
        .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = compute_queue_family_,
    };
    return vk::raii::CommandPool( device_, pool_info );
}

vma::Allocator Context::createAllocator() {
    const vma::VulkanFunctions functions{
        .vkGetInstanceProcAddr = vkGetInstanceProcAddr,
        .vkGetDeviceProcAddr = vkGetDeviceProcAddr,
    };
    const vma::AllocatorCreateInfo allocator_info{
        .flags = vma::AllocatorCreateFlagBits::eBufferDeviceAddress,
        .physicalDevice = *physical_device_,
        .device = *device_,
        .pVulkanFunctions = &functions,
        .instance = *instance_,
        .vulkanApiVersion = VK_API_VERSION_1_3,
    };
    return vma::createAllocator( allocator_info );
}

vk::Buffer Context::placeholderBuffer() {
    if ( placeholder_buffer_ ) return placeholder_buffer_;

    const vk::BufferCreateInfo info{
        .size = 256,
        .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst |
                 vk::BufferUsageFlagBits::eShaderDeviceAddress,
        .sharingMode = vk::SharingMode::eExclusive };
    const vma::AllocationCreateInfo alloc_info{ .usage = vma::MemoryUsage::eAuto };
    std::tie( placeholder_allocation_, placeholder_buffer_ ) = allocator_.createBuffer( info, alloc_info );
    return placeholder_buffer_;
}

void Context::ensureImmediateResources() {
    if ( *immediate_command_ ) return;
    vk::raii::CommandBuffers buffers(
        device_, vk::CommandBufferAllocateInfo{ .commandPool = *command_pool_,
                                                .level = vk::CommandBufferLevel::ePrimary,
                                                .commandBufferCount = 1 } );
    immediate_command_ = std::move( buffers.front() );
    immediate_fence_ = vk::raii::Fence( device_, vk::FenceCreateInfo{ .flags = vk::FenceCreateFlagBits::eSignaled } );
}

void Context::waitForPlan() {
    vk::Fence fence = nullptr;
    {
        const std::lock_guard lock( plan_mutex_ );
        fence = plan_fence_;
    }
    if ( fence )
        while ( device_.waitForFences( { fence }, VK_TRUE, UINT64_MAX ) == vk::Result::eTimeout ) {}
}

void Context::submitPlan( vk::CommandBuffer command ) {
    const std::lock_guard lock( plan_mutex_ );
    if ( !plan_fence_ ) return;
    device_.resetFences( { plan_fence_ } );
    const vk::SubmitInfo submit{ .commandBufferCount = 1, .pCommandBuffers = &command };
    compute_queue_.submit( { submit }, plan_fence_ );
}

void Context::oneTimeSubmit( const std::function<void( const vk::raii::CommandBuffer& )>& record ) {
    const std::lock_guard lock( immediate_mutex_ );
    ensureImmediateResources();

    while ( device_.waitForFences( { *immediate_fence_ }, VK_TRUE, UINT64_MAX ) == vk::Result::eTimeout ) {}
    device_.resetFences( { *immediate_fence_ } );

    immediate_command_.reset();
    immediate_command_.begin( vk::CommandBufferBeginInfo{ .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit } );
    record( immediate_command_ );
    immediate_command_.end();

    const vk::CommandBuffer raw = *immediate_command_;
    const vk::SubmitInfo submit_info{ .commandBufferCount = 1, .pCommandBuffers = &raw };
    compute_queue_.submit( submit_info, *immediate_fence_ );

    while ( device_.waitForFences( { *immediate_fence_ }, VK_TRUE, UINT64_MAX ) == vk::Result::eTimeout ) {}
}

}
