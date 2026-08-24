// PHOENIX_vulkan_test — B234 subplan 21 phase B smoke test.
//
// Proves on the real machine that the two pieces that exist do what they claim:
//   1. the capability probe enumerates devices without a Vulkan SDK install,
//   2. VK::Context brings up a headless compute device (no surface/swapchain),
//   3. BufferVulkan round-trips data host -> device -> host and zeroes on
//      device, with a real buffer device address.
// Exit code 0 on success, 1 on any mismatch, 2 when the machine has no Vulkan
// device at all (nothing to test, not a failure of this code).

#include <cstdint>
#include <iostream>
#include <vector>

#include "backend/vulkan/buffer_vulkan.hpp"
#include "backend/vulkan/vk_capabilities.hpp"
#include "backend/vulkan/vk_context.hpp"

namespace {

int failures = 0;

void check( bool condition, const std::string& what ) {
    std::cout << ( condition ? "  PASS  " : "  FAIL  " ) << what << std::endl;
    if ( !condition ) failures++;
}

} // namespace

int main( int argc, char** argv ) {
    const std::string hint = ( argc > 1 ) ? argv[1] : std::string{};

    std::cout << "--- Vulkan capability probe ---" << std::endl;
    const auto& devices = PHOENIX::VK::enumerateDevices();
    if ( devices.empty() ) {
        std::cout << "No Vulkan device found on this machine; nothing to test." << std::endl;
        return 2;
    }
    for ( const auto& d : devices ) {
        std::cout << "  [" << d.index << "] " << d.name << " (" << d.type << ")" << std::endl;
        std::cout << "        Vulkan " << d.api_version << ", driver " << d.driver_version << std::endl;
        std::cout << "        shaderFloat64: " << ( d.shader_float64 ? "yes" : "no" ) << "   shaderFloat16: " << ( d.shader_float16 ? "yes" : "no" )
                  << "   storageBuffer16BitAccess: " << ( d.storage_16bit ? "yes" : "no" ) << std::endl;
        std::cout << "        bufferDeviceAddress: " << ( d.buffer_device_address ? "yes" : "no" )
                  << "   maxComputeWorkGroupInvocations: " << d.max_workgroup_invocations << std::endl;
    }
    std::cout << "  selected index: " << PHOENIX::VK::selectDevice( hint ) << std::endl;
    const std::string refusal = PHOENIX::VK::refuseFp64Message( hint );
    std::cout << "  fp64 refusal:   " << ( refusal.empty() ? "(none — fp64 runs are allowed)" : refusal ) << std::endl;

    std::cout << "--- Context ---" << std::endl;
    PHOENIX::VK::Context context( PHOENIX::VK::ContextCreateInfo{ .device_hint = hint } );
    const auto& caps = context.capabilities();
    std::cout << "  device:  " << caps.name << " (" << caps.type << ")" << std::endl;
    std::cout << "  fp64:    " << ( caps.shader_float64 ? "supported" : "NOT supported" ) << std::endl;
    std::cout << "  fp16:    " << ( caps.shader_float16 ? "supported" : "NOT supported" ) << std::endl;
    check( caps.buffer_device_address, "selected device supports bufferDeviceAddress" );
    check( *context.device() != VK_NULL_HANDLE, "logical device created" );
    check( *context.computeQueue() != VK_NULL_HANDLE, "compute queue acquired (family " + std::to_string( context.computeQueueFamily() ) + ")" );
    check( context.allocator() != nullptr, "VMA allocator created" );

    std::cout << "--- BufferVulkan ---" << std::endl;
    constexpr size_t count = 4096;
    PHOENIX::BufferVulkan buffer( context, count * sizeof( uint32_t ), PHOENIX::BufferPersistence::PersistentBoth, "smoke" );

    check( buffer.devicePtr() == nullptr, "devicePtr() is null (Vulkan has no flat host-visible device pointer)" );
    check( buffer.deviceAddress() != 0, "deviceAddress() returns a real buffer device address" );
    check( buffer.sizeBytes() == count * sizeof( uint32_t ), "sizeBytes() matches the requested size" );

    auto* host = static_cast<uint32_t*>( buffer.hostPtr() );
    for ( size_t i = 0; i < count; i++ ) host[i] = (uint32_t)( i * 7 + 1 );
    buffer.set();

    // Scribble over the host mirror so a no-op get() cannot pass by accident.
    for ( size_t i = 0; i < count; i++ ) host[i] = 0xdeadbeef;
    buffer.get();

    bool round_trip = true;
    for ( size_t i = 0; i < count; i++ ) round_trip = round_trip && ( host[i] == (uint32_t)( i * 7 + 1 ) );
    check( round_trip, "set() / get() round-trip preserves every element" );

    buffer.zeroDevice();
    buffer.get();
    bool zeroed = true;
    for ( size_t i = 0; i < count; i++ ) zeroed = zeroed && ( host[i] == 0u );
    check( zeroed, "zeroDevice() clears the whole device side" );

    // Partial transfers on the device side, bypassing the host mirror.
    const std::vector<uint32_t> patch( 16, 0xa5a5a5a5 );
    buffer.copyIn( 64 * sizeof( uint32_t ), patch.size() * sizeof( uint32_t ), patch.data() );
    std::vector<uint32_t> read_back( patch.size(), 0 );
    buffer.copyOut( 64 * sizeof( uint32_t ), read_back.size() * sizeof( uint32_t ), read_back.data() );
    check( read_back == patch, "copyIn() / copyOut() transfer the requested sub-range at the requested offset" );

    std::cout << ( failures == 0 ? "ALL CHECKS PASSED" : "FAILURES: " + std::to_string( failures ) ) << std::endl;
    return failures == 0 ? 0 : 1;
}
