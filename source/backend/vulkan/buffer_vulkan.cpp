/**
 * @file buffer_vulkan.cpp
 * @brief Vulkan buffer allocation, host transfer and device-address publication.
 */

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

/**
 * @brief One host-visible mapped allocation, released on scope exit.
 * Kept local to the transfer rather than made a second Buffer subclass: staging is
 * an implementation detail and must never enter the lazy-allocation protocol.
 */
struct Staging {
    /**
     * @brief Allocates @p bytes of mapped staging memory for one transfer.
     * @param[in,out] context [VK::Context&] Context whose allocator creates the buffer.
     * @param[in] bytes [size_t] Allocation size in bytes.
     * @param[in] usage [vk::BufferUsageFlags] Buffer usage flags.
     * @param[in] for_readback [bool] true for a host-read (device-to-host) buffer, false for a host-write one.
     */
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
        std::tie( allocation_, buffer ) = context_.allocator().createBuffer( buffer_info, allocation_info, info );
        mapped = info.pMappedData;
    }

    /**
     * @brief Releases the staging allocation.
     */
    ~Staging() {
        if ( buffer && allocation_ ) context_.allocator().destroyBuffer( buffer, allocation_ );
    }

    /**
     * @brief Non-copyable: owns the staging allocation.
     */
    Staging( const Staging& ) = delete;
    /**
     * @brief Non-copyable: owns the staging allocation.
     * @return [Staging&] Never returns; the operator is deleted.
     */
    Staging& operator=( const Staging& ) = delete;

    vk::Buffer buffer = nullptr; ///< Staging buffer handle.
    void* mapped = nullptr; ///< Persistent host mapping of the allocation.

   private:
    VK::Context& context_; ///< Context whose allocator owns the allocation.
    vma::Allocation allocation_ = nullptr; ///< VMA allocation behind buffer.
};

}

BufferVulkan::BufferVulkan( VK::Context& context, size_t bytes, BufferPersistence flags, const std::string& name )
    : BufferBase( bytes, flags, name ), context_( context ) {
}

BufferVulkan::~BufferVulkan() {
    try {
        freeDevice();
    } catch ( const std::exception& ) {
    }
    freeHost();
}

bool BufferVulkan::ensureDevice() {
    if ( device_ ) return true;
    if ( bytes_ == 0 ) return false;

    const vk::BufferCreateInfo buffer_info{
        .size = bytes_,
        .usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst |
                 vk::BufferUsageFlagBits::eShaderDeviceAddress,
        .sharingMode = vk::SharingMode::eExclusive,
    };
    const bool want_mapped = bytes_ <= kMappedThreshold;
    vma::AllocationCreateInfo allocation_info{ .usage = vma::MemoryUsage::eAutoPreferDevice };
    if ( want_mapped )
        allocation_info.flags = vma::AllocationCreateFlagBits::eMapped |
                                vma::AllocationCreateFlagBits::eHostAccessSequentialWrite |
                                vma::AllocationCreateFlagBits::eHostAccessAllowTransferInstead;

    try {
        vma::AllocationInfo info{};
        std::tie( allocation_, device_ ) = context_.allocator().createBuffer( buffer_info, allocation_info, info );
        if ( want_mapped && info.pMappedData ) {
            const vk::MemoryPropertyFlags props = context_.allocator().getAllocationMemoryProperties( allocation_ );
            if ( props & vk::MemoryPropertyFlagBits::eHostVisible )
                mapped_ = info.pMappedData;
        }
    } catch ( const std::exception& e ) {
        device_ = nullptr;
        allocation_ = nullptr;
        mapped_ = nullptr;
        fatal( "BufferVulkan '" + name_ + "': allocation failed (" + std::to_string( bytes_ ) + " bytes): " + e.what() );
    }

    const vk::BufferDeviceAddressInfo address_info{ .buffer = device_ };
    address_ = context_.device().getBufferAddress( address_info );
    VK::AllocationRegistry::instance().add( address_, bytes_, device_ );
    return true;
}

DeviceAddress BufferVulkan::deviceAddress() {
    if ( not ensureDevice() ) return 0;
    return (DeviceAddress)address_;
}

void BufferVulkan::copyIn( size_t offset, size_t bytes, const void* src ) {
    if ( bytes == 0 ) return;
    if ( not ensureDevice() ) return;

    if ( mapped_ ) {
        std::memcpy( static_cast<unsigned char*>( mapped_ ) + offset, src, bytes );
        context_.allocator().flushAllocation( allocation_, offset, bytes );
        return;
    }

    Staging staging( context_, bytes, vk::BufferUsageFlagBits::eTransferSrc, false );
    std::memcpy( staging.mapped, src, bytes );

    context_.oneTimeSubmit( [&]( const vk::raii::CommandBuffer& command_buffer ) {
        const vk::BufferCopy region{ .srcOffset = 0, .dstOffset = offset, .size = bytes };
        command_buffer.copyBuffer( staging.buffer, device_, region );
    } );
}

void BufferVulkan::copyOut( size_t offset, size_t bytes, void* dst ) {
    if ( bytes == 0 ) return;
    if ( not device_ ) return;

    if ( mapped_ ) {
        context_.allocator().invalidateAllocation( allocation_, offset, bytes );
        std::memcpy( dst, static_cast<const unsigned char*>( mapped_ ) + offset, bytes );
        return;
    }

    Staging staging( context_, bytes, vk::BufferUsageFlagBits::eTransferDst, true );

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
        context_.device().waitIdle();
        VK::AllocationRegistry::instance().remove( address_ );
        context_.allocator().destroyBuffer( device_, allocation_ );
        device_ = nullptr;
        allocation_ = nullptr;
        address_ = 0;
        mapped_ = nullptr;
    }
}

}
