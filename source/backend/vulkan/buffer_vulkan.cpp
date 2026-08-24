#include "backend/vulkan/buffer_vulkan.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>

#include "backend/vulkan/vk_allocation_registry.hpp"
#include "backend/vulkan/vk_context.hpp"
#include "misc/commandline_io.hpp"
#include "misc/escape_sequences.hpp"

namespace PHOENIX {

namespace {

// A host-visible, mapped scratch allocation used for one transfer and thrown
// away. Kept as a local RAII helper rather than a second Buffer subclass:
// staging is an implementation detail of the transfer, not a PHOENIX buffer,
// and it must never appear in the persistence/lazy-allocation protocol.
struct Staging {
    Staging( VK::Context& context, size_t bytes, vk::BufferUsageFlags usage, bool for_readback ) : context_( context ) {
        const vk::BufferCreateInfo buffer_info{
            .size = bytes,
            .usage = usage,
            .sharingMode = vk::SharingMode::eExclusive,
        };
        const vma::AllocationCreateInfo allocation_info{
            .flags = vma::AllocationCreateFlagBits::eMapped |
                     ( for_readback ? vma::AllocationCreateFlagBits::eHostAccessRandom : vma::AllocationCreateFlagBits::eHostAccessSequentialWrite ),
            .usage = vma::MemoryUsage::eAuto,
        };
        vma::AllocationInfo info{};
        // VMA-Hpp returns (allocation, buffer), in that order.
        std::tie( allocation_, buffer ) = context_.allocator().createBuffer( buffer_info, allocation_info, info );
        mapped = info.pMappedData;
    }

    ~Staging() {
        if ( buffer && allocation_ ) context_.allocator().destroyBuffer( buffer, allocation_ );
    }

    Staging( const Staging& ) = delete;
    Staging& operator=( const Staging& ) = delete;

    vk::Buffer buffer = nullptr;
    void* mapped = nullptr;

   private:
    VK::Context& context_;
    vma::Allocation allocation_ = nullptr;
};

} // namespace

BufferVulkan::BufferVulkan( VK::Context& context, size_t bytes, BufferPersistence flags, const std::string& name )
    : context_( context ), bytes_( bytes ), persistence_( flags ), name_( name ) {
    // At least one persistence flag must be set.
    if ( not persistentHost() and not persistentDevice() ) {
        std::cout << PHOENIX::CLIO::prettyPrint( "Buffer '" + name_ + "': at least one of persistent_host / persistent_device must be set.", PHOENIX::CLIO::Control::Error ) << std::endl;
    }
}

BufferVulkan::~BufferVulkan() {
    freeDevice();
    freeHost();
}

bool BufferVulkan::ensureDevice() {
    if ( device_ ) return true;
    if ( bytes_ == 0 ) return false;

    const vk::BufferCreateInfo buffer_info{
        .size = bytes_,
        // eShaderDeviceAddress is what makes deviceAddress() legal; the two
        // transfer bits are what makes get()/set()/copy*() legal. Every PHOENIX
        // buffer needs all four, so there is no usage parameter to get wrong.
        .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst |
                 vk::BufferUsageFlagBits::eShaderDeviceAddress,
        .sharingMode = vk::SharingMode::eExclusive,
    };
    const vma::AllocationCreateInfo allocation_info{ .usage = vma::MemoryUsage::eAutoPreferDevice };

    try {
        // VMA-Hpp returns (allocation, buffer), in that order.
        std::tie( allocation_, device_ ) = context_.allocator().createBuffer( buffer_info, allocation_info );
    } catch ( const std::exception& e ) {
        device_ = nullptr;
        allocation_ = nullptr;
        std::cout << PHOENIX::CLIO::prettyPrint( "BufferVulkan '" + name_ + "': allocation failed (" + std::to_string( bytes_ ) + " bytes): " + e.what(), PHOENIX::CLIO::Control::Error ) << std::endl;
        return false;
    }

    // Publish {address -> handle} the moment the allocation exists. Consumers
    // that only ever see a device address (Compute::Device::FFT takes a void*,
    // the DSL kernels take an address) cannot recover the VkBuffer any other
    // way: Vulkan has no address -> buffer query. See vk_allocation_registry.hpp.
    const vk::BufferDeviceAddressInfo address_info{ .buffer = device_ };
    address_ = context_.device().getBufferAddress( address_info );
    VK::AllocationRegistry::instance().add( address_, bytes_, device_ );
    return true;
}

DeviceAddress BufferVulkan::deviceAddress() {
    if ( not ensureDevice() ) return 0;
    return (DeviceAddress)address_;
}

void* BufferVulkan::hostPtr() {
    if ( not host_ ) {
        if ( bytes_ == 0 ) return nullptr;
        host_ = std::malloc( bytes_ );
    }
    return host_;
}

void BufferVulkan::get() {
    if ( bytes_ == 0 ) return;
    if ( not device_ ) return; // nothing on the device yet
    void* h = hostPtr();
    // Blocking copy: the host side may be freed right after, so it must not be
    // read/written asynchronously after this call returns.
    copyOut( 0, bytes_, h );
    if ( not persistentHost() ) freeHost();
}

void BufferVulkan::set() {
    if ( bytes_ == 0 ) return;
    if ( not host_ ) return; // nothing on the host yet
    copyIn( 0, bytes_, host_ );
    if ( not persistentDevice() ) freeDevice();
}

void BufferVulkan::copyIn( size_t offset, size_t bytes, const void* src ) {
    if ( bytes == 0 ) return;
    if ( not ensureDevice() ) return;

    Staging staging( context_, bytes, vk::BufferUsageFlagBits::eTransferSrc, /*for_readback=*/false );
    std::memcpy( staging.mapped, src, bytes );

    context_.oneTimeSubmit( [&]( const vk::raii::CommandBuffer& command_buffer ) {
        const vk::BufferCopy region{ .srcOffset = 0, .dstOffset = offset, .size = bytes };
        command_buffer.copyBuffer( staging.buffer, device_, region );
    } );
}

void BufferVulkan::copyOut( size_t offset, size_t bytes, void* dst ) {
    if ( bytes == 0 ) return;
    if ( not device_ ) return; // nothing on the device yet

    Staging staging( context_, bytes, vk::BufferUsageFlagBits::eTransferDst, /*for_readback=*/true );

    context_.oneTimeSubmit( [&]( const vk::raii::CommandBuffer& command_buffer ) {
        const vk::BufferCopy region{ .srcOffset = offset, .dstOffset = 0, .size = bytes };
        command_buffer.copyBuffer( device_, staging.buffer, region );
    } );

    std::memcpy( dst, staging.mapped, bytes );
}

void BufferVulkan::zeroDevice() {
    if ( bytes_ == 0 or not device_ ) return;
    context_.oneTimeSubmit( [&]( const vk::raii::CommandBuffer& command_buffer ) {
        command_buffer.fillBuffer( device_, 0, VK_WHOLE_SIZE, 0u );
    } );
}

void BufferVulkan::freeDevice() {
    if ( device_ ) {
        // A pending transfer would be reading this allocation; oneTimeSubmit is
        // blocking, so nothing can still be in flight here — but the device
        // must be idle for the JIT's asynchronous plan submissions too, which
        // is why this waits rather than assuming.
        context_.device().waitIdle();
        // Deregister BEFORE destroying: after this point the address may be
        // handed out again to a different allocation, and a stale entry would
        // resolve to a destroyed VkBuffer.
        VK::AllocationRegistry::instance().remove( address_ );
        context_.allocator().destroyBuffer( device_, allocation_ );
        device_ = nullptr;
        allocation_ = nullptr;
        address_ = 0;
    }
}

void BufferVulkan::freeHost() {
    if ( host_ ) {
        std::free( host_ );
        host_ = nullptr;
    }
}

} // namespace PHOENIX
