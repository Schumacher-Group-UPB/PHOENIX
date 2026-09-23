// VulkanContext + the vulkan-free capability probe (include/backend/vulkan/).
//
// HOST-COMPILER ONLY (cl.exe / g++). Nothing here may be pulled into an
// nvcc translation unit; the Vulkan backend reaches nvcc-side code exclusively
// through backend/vulkan/dispatcher_vulkan.hpp, which is Vulkan-header free.

// Storage for vulkan-hpp's dynamic dispatcher, required exactly once per binary
// when VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1. Must precede the Vulkan includes.
#include "backend/vulkan/vk_common.hpp"
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

#include "backend/vulkan/vk_context.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <iostream>
#include <stdexcept>

#include "misc/print.hpp"

namespace PHOENIX::VK {

namespace {

// volkInitialize() opens the loader that ships with the GPU driver and fills
// volk's global entry-point table; vulkan-hpp's default dispatcher is seeded
// from the same vkGetInstanceProcAddr so the two never disagree about which
// loader they are talking to. Both are process-global, hence once per process.
bool initLoader() {
    static const bool ok = [] {
        if ( volkInitialize() != VK_SUCCESS ) return false;
        VULKAN_HPP_DEFAULT_DISPATCHER.init( vkGetInstanceProcAddr );
        return true;
    }();
    return ok;
}

std::string versionString( uint32_t v ) {
    return std::to_string( VK_API_VERSION_MAJOR( v ) ) + "." + std::to_string( VK_API_VERSION_MINOR( v ) ) + "." + std::to_string( VK_API_VERSION_PATCH( v ) );
}

// Device-type ranking. A software rasterizer (llvmpipe/lavapipe reports
// eCpu) is perfectly usable for a correctness run, so it is kept in the list —
// but it scores below every real device, so it is only ever selected when it is
// the only candidate or the user named it via the hint.
int preferenceFor( vk::PhysicalDeviceType type ) {
    switch ( type ) {
        case vk::PhysicalDeviceType::eDiscreteGpu: return 4;
        case vk::PhysicalDeviceType::eIntegratedGpu: return 3;
        case vk::PhysicalDeviceType::eVirtualGpu: return 2;
        case vk::PhysicalDeviceType::eCpu: return 1;
        default: return 0;
    }
}

const char* typeName( vk::PhysicalDeviceType type ) {
    switch ( type ) {
        case vk::PhysicalDeviceType::eDiscreteGpu: return "discrete GPU";
        case vk::PhysicalDeviceType::eIntegratedGpu: return "integrated GPU";
        case vk::PhysicalDeviceType::eVirtualGpu: return "virtual GPU";
        case vk::PhysicalDeviceType::eCpu: return "CPU (software)";
        default: return "other";
    }
}

bool containsInsensitive( const std::string& haystack, const std::string& needle ) {
    if ( needle.empty() ) return true;
    const auto lower = []( std::string s ) {
        std::transform( s.begin(), s.end(), s.begin(), []( unsigned char c ) { return (char)std::tolower( c ); } );
        return s;
    };
    return lower( haystack ).find( lower( needle ) ) != std::string::npos;
}

// Read one physical device's capabilities. Feature chains beyond Vulkan 1.0 are
// only queried when the device advertises the matching core version — asking a
// 1.1 driver for VkPhysicalDeviceVulkan12Features is undefined behaviour, not a
// graceful "all false".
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

// Instance extensions/layers we would LIKE. Everything optional is filtered
// against what the loader actually offers, so a machine without the validation
// layer (i.e. any machine without a Vulkan SDK install) still runs.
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

bool layerAvailable( const char* name, const std::vector<vk::LayerProperties>& have ) {
    for ( const auto& l : have )
        if ( std::strcmp( name, l.layerName ) == 0 ) return true;
    return false;
}

#ifndef NDEBUG
VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback( vk::DebugUtilsMessageSeverityFlagBitsEXT, vk::DebugUtilsMessageTypeFlagsEXT,
                                              const vk::DebugUtilsMessengerCallbackDataEXT* data, void* ) {
    PHOENIX::print::debug( std::string( "[vulkan] " ) + ( data && data->pMessage ? data->pMessage : "" ) );
    return VK_FALSE;
}
#endif

// The throwaway instance the capability probe needs. Created and destroyed
// entirely inside enumerateDevices() so it never coexists with a Context's
// instance — vulkan-hpp's dispatcher is global, and two live instances writing
// it is exactly the kind of aliasing that produces impossible-to-read crashes.
vk::ApplicationInfo applicationInfo() {
    return vk::ApplicationInfo{
        .pApplicationName = "PHOENIX",
        .applicationVersion = VK_MAKE_API_VERSION( 0, 1, 0, 0 ),
        .pEngineName = "PHOENIX",
        .engineVersion = VK_MAKE_API_VERSION( 0, 1, 0, 0 ),
        .apiVersion = VK_API_VERSION_1_3,
    };
}

} // namespace

const std::vector<DeviceInfo>& enumerateDevices() {
    static const std::vector<DeviceInfo> devices = []() -> std::vector<DeviceInfo> {
        std::vector<DeviceInfo> result;
        if ( !initLoader() ) return result; // no loader / no driver: not an error

        // Every failure below means "this machine has no usable Vulkan", which
        // is a normal state for a CUDA-only run — report it as an empty list,
        // never as an exception escaping into startup.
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

        // The probe instance is gone; leave the dispatcher on the loader-level
        // entry points so a later Context::createInstance starts from a clean
        // state rather than from pointers into a destroyed instance.
        VULKAN_HPP_DEFAULT_DISPATCHER.init( vkGetInstanceProcAddr );
        return result;
    }();
    return devices;
}

int selectDevice( const std::string& hint ) {
    const auto& devices = enumerateDevices();

    // Two passes, so a hint that matches nothing degrades to "best available"
    // instead of failing the run on a stale --device string.
    for ( bool honour_hint : { true, false } ) {
        if ( honour_hint && hint.empty() ) continue;
        int best = -1;
        for ( const auto& d : devices ) {
            // bufferDeviceAddress is not a preference, it is the entry ticket:
            // without it the halo kernels' subgrid pointer arrays cannot be
            // expressed at all.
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
    // An explicit --gpu N wins, but only if that device could actually run:
    // silently accepting an index without bufferDeviceAddress would trade a
    // clear "best available" fallback for a confusing failure during device
    // creation.
    if ( index_hint >= 0 && index_hint < (int)devices.size() && devices[index_hint].buffer_device_address )
        return index_hint;
    return selectDevice( name_hint );
}

std::string refuseFp64Message( int index_hint, const std::string& name_hint ) {
    // Resolved the SAME way the run resolves it, index included. Checking the
    // preferred device while the run uses `--gpu 1` would let an fp64 request
    // through on a device that cannot execute it, turning a clear startup
    // refusal into an obscure failure later — and picking an integrated GPU by
    // index is exactly when the two answers differ.
    const int index = selectDevice( index_hint, name_hint );
    if ( index < 0 ) return {}; // no device at all — a different error path's job
    const auto& device = enumerateDevices()[index];
    if ( device.shader_float64 ) return {};
    return "Vulkan device '" + device.name + "' does not support double precision (shaderFloat64).";
}

std::string refuseFp64Message( const std::string& hint ) {
    return refuseFp64Message( -1, hint );
}

namespace {

// Resolves the device the run will use, before any Vulkan object of this
// Context exists. Shared with the refusal/report paths through selectDevice, so
// the message and the run can never name different devices.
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

} // namespace

Context::Context( const ContextCreateInfo& create_info )
    : capabilities_( resolveDevice( create_info ) ),
      loader_( vkGetInstanceProcAddr ),
      instance_( createInstance( create_info ) ),
      physical_device_( pickPhysicalDevice( create_info ) ),
      device_( createDevice() ),
      compute_queue_( device_, compute_queue_family_, 0 ),
      command_pool_( createCommandPool() ),
      allocator_( createAllocator() ) {
    // Deliberately in the BODY, not in the member list: the messenger is
    // declared after instance_, so during instance_'s own initializer it does
    // not exist yet and assigning to it destroys a garbage handle.
    createDebugMessenger();
}

Context::~Context() {
    if ( placeholder_buffer_ ) {
        allocator_.destroyBuffer( placeholder_buffer_, placeholder_allocation_ );
        placeholder_buffer_ = nullptr;
    }
    // VMA-Hpp hands out a plain handle, so the allocator is the one member that
    // does not clean itself up. It must go before the device (the raii members
    // below it in declaration order) — hence here rather than in a member.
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
    // Debug builds only, and both strictly best-effort: the validation layer is
    // part of the Vulkan SDK, which this build explicitly does not require.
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
    // capabilities_ already decided WHICH device; this only re-fetches the
    // handle from this Context's own instance, by the enumeration index the
    // probe recorded.
    vk::raii::PhysicalDevices physical_devices( instance_ );
    if ( capabilities_.index >= physical_devices.size() )
        throw std::runtime_error( "Vulkan backend: the device set changed between capability probe and device creation." );
    return physical_devices[capabilities_.index];
}

vk::raii::Device Context::createDevice() {
    // Queue-family selection: the first family that reports eCompute. Headless
    // compute needs nothing else — transfers are recorded on the same queue,
    // which every compute-capable family implicitly supports.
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

    // Only bufferDeviceAddress is required. The rest is enabled WHEN PRESENT so
    // the JIT can emit fp64/fp16 kernels on devices that have them, and simply
    // reports them as unsupported elsewhere.
    vk::PhysicalDeviceFeatures features10{};
    features10.shaderFloat64 = capabilities_.shader_float64 ? VK_TRUE : VK_FALSE;

    vk::PhysicalDeviceVulkan11Features features11{};
    features11.storageBuffer16BitAccess = capabilities_.storage_16bit ? VK_TRUE : VK_FALSE;

    vk::PhysicalDeviceVulkan12Features features12{};
    features12.bufferDeviceAddress = VK_TRUE;
    features12.shaderFloat16 = capabilities_.shader_float16 ? VK_TRUE : VK_FALSE;

    // synchronization2 is REQUIRED, not opportunistic: the dispatcher separates
    // consecutive dispatches in its recorded plan with vkCmdPipelineBarrier2,
    // which is the whole reason those dispatches see each other's writes. The
    // barrier silently does nothing without this feature (the validation layer
    // reports it; a release run would just produce wrong physics).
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
    // eResetCommandBuffer: oneTimeSubmit() re-records its persistent immediate
    // command buffer in place, and the dispatcher re-records its plan command
    // buffer, so both need a pool that permits reset.
    const vk::CommandPoolCreateInfo pool_info{
        .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = compute_queue_family_,
    };
    return vk::raii::CommandPool( device_, pool_info );
}

vma::Allocator Context::createAllocator() {
    // With VK_NO_PROTOTYPES there are no linked vk* symbols for VMA to call, so
    // it gets the two loader entry points explicitly and resolves the rest.
    const vma::VulkanFunctions functions{
        .vkGetInstanceProcAddr = vkGetInstanceProcAddr,
        .vkGetDeviceProcAddr = vkGetDeviceProcAddr,
    };
    const vma::AllocatorCreateInfo allocator_info{
        // Without this flag VMA allocates memory that cannot back a
        // vkGetBufferDeviceAddress query, which every PHOENIX buffer needs.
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

    // Deliberately tiny and device-local: nothing ever reads or writes it. The
    // usage flags mirror a real matrix buffer so it satisfies any descriptor a
    // kernel binding might expect.
    const vk::BufferCreateInfo info{
        .size = 256,
        .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst |
                 vk::BufferUsageFlagBits::eShaderDeviceAddress,
        .sharingMode = vk::SharingMode::eExclusive };
    const vma::AllocationCreateInfo alloc_info{ .usage = vma::MemoryUsage::eAuto };
    // VMA-Hpp returns {allocation, buffer} in that order.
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
    // Signalled so the first wait returns immediately.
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
    // One shared buffer, so submissions are serialized. Cheap: the critical
    // section is host-side recording plus a fence wait, and the callers are
    // already effectively serialized.
    //
    // No plan-fence wait here: the dispatcher's plan is submitted by a BLOCKING
    // replayPlan() (see DispatcherVulkan), so by the time any immediate work
    // runs the plan has already retired. That also keeps every vkWaitForFences /
    // vkResetFences on the plan fence on the solver thread, where the external
    // synchronization Vulkan requires is trivially satisfied.
    const std::lock_guard lock( immediate_mutex_ );
    ensureImmediateResources();

    // The buffer must be idle before it is reset. Waiting on THIS buffer's fence
    // rather than the whole queue scopes the wait to the work that actually
    // matters.
    while ( device_.waitForFences( { *immediate_fence_ }, VK_TRUE, UINT64_MAX ) == vk::Result::eTimeout ) {}
    device_.resetFences( { *immediate_fence_ } );

    immediate_command_.reset();
    immediate_command_.begin( vk::CommandBufferBeginInfo{ .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit } );
    record( immediate_command_ );
    immediate_command_.end();

    const vk::CommandBuffer raw = *immediate_command_;
    const vk::SubmitInfo submit_info{ .commandBufferCount = 1, .pCommandBuffers = &raw };
    compute_queue_.submit( submit_info, *immediate_fence_ );

    // Blocking semantics: every caller needs the work complete on return.
    while ( device_.waitForFences( { *immediate_fence_ }, VK_TRUE, UINT64_MAX ) == vk::Result::eTimeout ) {}
}

} // namespace PHOENIX::VK
