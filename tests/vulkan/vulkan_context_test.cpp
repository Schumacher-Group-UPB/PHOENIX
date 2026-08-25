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
#include "backend/vulkan/vk_kernel_layout.hpp"

namespace {

int failures = 0;

void check( bool condition, const std::string& what ) {
    std::cout << ( condition ? "  PASS  " : "  FAIL  " ) << what << std::endl;
    if ( !condition ) failures++;
}

// Reflection -> binding layout, pinned against the two shapes that were decoded
// out of the emitted SPIR-V by hand (see vk_kernel_layout.hpp). These strings are
// slangc's real output for the sum_to_input and halo_sync kernels, trimmed to the
// fields the parser reads; they are fixtures on purpose, so this check needs no
// device and no slangc, and fails loudly if the mapping ever drifts.
void checkKernelLayout() {
    std::cout << "--- kernel layout (reflection -> Vulkan bindings) ---" << std::endl;

    // sum_to_input: three buffers plus a one-member Arguments struct. The struct
    // is flattened, and its field index is RELATIVE to the struct's own index
    // (3 + 0 = 3), which is what the SPIR-V shows for `arguments.float32`.
    const std::string sum_to_input = R"JSON({
      "entryPoints": [{
        "name": "sum_to_input",
        "parameters": [
          { "name": "k",   "binding": {"kind":"descriptorTableSlot","index":0} },
          { "name": "in",  "binding": {"kind":"descriptorTableSlot","index":1} },
          { "name": "out", "binding": {"kind":"descriptorTableSlot","index":2} },
          { "name": "arguments", "binding": {"kind":"descriptorTableSlot","index":3},
            "type": { "kind":"struct", "name":"Arguments",
                      "fields": [ { "name":"float32", "binding": {"kind":"descriptorTableSlot","index":0} } ] } },
          { "name": "tid" }
        ]
      }]
    })JSON";

    try {
        const PHOENIX::VK::KernelLayout l = PHOENIX::VK::parseKernelLayout( sum_to_input );
        check( l.bindings.size() == 4, "sum_to_input: 4 storage-buffer bindings (Arguments flattened)" );
        check( !l.hasPushConstants(), "sum_to_input: no push-constant range" );
        bool ordered = l.bindings.size() == 4 && l.bindings[0].name == "k" && l.bindings[0].binding == 0 &&
                       l.bindings[1].name == "in" && l.bindings[1].binding == 1 &&
                       l.bindings[2].name == "out" && l.bindings[2].binding == 2 &&
                       l.bindings[3].name == "arguments.float32" && l.bindings[3].binding == 3;
        check( ordered, "sum_to_input: bindings match the decoded SPIR-V (k=0, in=1, out=2, arguments.float32=3)" );
        bool set0 = true;
        for ( const auto& b : l.bindings ) set0 = set0 && b.set == 0;
        check( set0, "sum_to_input: everything lands in descriptor set 0" );
    } catch ( const std::exception& e ) {
        check( false, std::string( "sum_to_input layout parses: " ) + e.what() );
    }

    // halo_sync: the Ptr<Ptr<T>> parameter is NOT a descriptor — slangc puts it
    // in the push-constant block as an 8-byte device address.
    const std::string halo_sync = R"JSON({
      "entryPoints": [{
        "name": "halo_sync",
        "parameters": [
          { "name": "subgrids", "binding": {"kind":"uniform","offset":0,"size":8} },
          { "name": "halo_map", "binding": {"kind":"descriptorTableSlot","index":0} },
          { "name": "tid" }
        ]
      }]
    })JSON";

    try {
        const PHOENIX::VK::KernelLayout l = PHOENIX::VK::parseKernelLayout( halo_sync );
        check( l.bindings.size() == 1 && l.bindings[0].name == "halo_map" && l.bindings[0].binding == 0,
               "halo_sync: only halo_map is a descriptor (binding 0)" );
        check( l.push_constants.size() == 1 && l.push_constants[0].name == "subgrids" &&
                   l.push_constants[0].offset == 0 && l.push_constants[0].size == 8,
               "halo_sync: the subgrids pointer is an 8-byte push constant at offset 0" );
        check( l.push_constant_size == 8, "halo_sync: push-constant block is 8 bytes" );
    } catch ( const std::exception& e ) {
        check( false, std::string( "halo_sync layout parses: " ) + e.what() );
    }

    // A binding kind the launch path cannot honour must fail loudly rather than
    // produce a pipeline that quietly binds nothing.
    const std::string unsupported = R"JSON({
      "entryPoints": [{ "name":"x", "parameters":[
        { "name":"tex", "binding": {"kind":"varyingInput","index":0} } ] }]
    })JSON";
    bool threw = false;
    try {
        (void)PHOENIX::VK::parseKernelLayout( unsupported );
    } catch ( const std::exception& ) {
        threw = true;
    }
    check( threw, "an unsupported binding kind is refused, not ignored" );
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

    checkKernelLayout();

    std::cout << ( failures == 0 ? "ALL CHECKS PASSED" : "FAILURES: " + std::to_string( failures ) ) << std::endl;
    return failures == 0 ? 0 : 1;
}
