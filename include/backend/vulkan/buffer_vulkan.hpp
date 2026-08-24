#pragma once

#include <string>

#include "backend/buffer.hpp"
#include "backend/vulkan/vk_common.hpp"

namespace PHOENIX::VK {
class Context;
}

namespace PHOENIX {

// Vulkan implementation of the backend-neutral Buffer. Owns one device-local
// VMA allocation and, on demand, one plain malloc'd host mirror — the same
// two-sided model as BufferCUDA, with the same lazy allocation and the same
// free-after-sync behaviour driven by the persistence flags.
//
// Transfers go through a per-call staging buffer and a blocking one-time
// submit. That is slower than cudaMemcpy, and deliberately so for now: Buffer's
// contract is "blocking, ordered with the backend's default submission
// context", and every caller (matrix host sync, file output, envelope upload)
// is off the hot path. The solver hot path never touches Buffer — matrices
// cache the device address at allocation time.
class BufferVulkan final : public Buffer {
   public:
    BufferVulkan( VK::Context& context, size_t bytes, BufferPersistence flags, const std::string& name );
    ~BufferVulkan() override;

    BufferVulkan( const BufferVulkan& ) = delete;
    BufferVulkan& operator=( const BufferVulkan& ) = delete;

    // Always nullptr. Vulkan has no host-dereferenceable device pointer: a
    // VkBuffer is a handle, and its contents are only reachable from a shader
    // or through a transfer command. Neutral code that needs to NAME the
    // allocation to a kernel uses deviceAddress() instead, which is exactly why
    // that verb exists on the Buffer interface.
    void* devicePtr() override { return nullptr; }

    // The real VK_KHR_buffer_device_address of the allocation; allocates the
    // device side on demand. The address is also published to
    // VK::AllocationRegistry, which is how a consumer that needs the VkBuffer
    // handle (VkFFT, descriptor writes, vkCmdCopyBuffer) gets back from an
    // address to the allocation — Vulkan itself offers no such lookup.
    DeviceAddress deviceAddress() override;

    void* hostPtr() override;

    void get() override;
    void set() override;

    void copyIn( size_t offset, size_t bytes, const void* src ) override;
    void copyOut( size_t offset, size_t bytes, void* dst ) override;
    void zeroDevice() override;

    bool persistentHost() const override { return ( persistence_ == BufferPersistence::PersistentHost || persistence_ == BufferPersistence::PersistentBoth ); }
    bool persistentDevice() const override { return ( persistence_ == BufferPersistence::PersistentDevice || persistence_ == BufferPersistence::PersistentBoth ); }

    size_t sizeBytes() const override { return bytes_; }

    void freeDevice() override;
    void freeHost() override;

    // The underlying handle, for the descriptor/barrier work the dispatcher
    // will do. Null until the device side is allocated.
    vk::Buffer handle() const { return device_; }

   private:
    // Allocates the device side if it is not there yet; returns false when the
    // buffer is empty or the allocation failed (mirrors BufferCUDA, which
    // reports the failure and hands back a null pointer rather than throwing).
    bool ensureDevice();

    VK::Context& context_;

    vk::Buffer device_ = nullptr;
    vma::Allocation allocation_ = nullptr;
    void* host_ = nullptr;

    // Cached at allocation time. It is also the registry key, so freeDevice()
    // can deregister without querying a handle it is about to destroy.
    vk::DeviceAddress address_ = 0;

    size_t bytes_ = 0;
    BufferPersistence persistence_ = BufferPersistence::PersistentBoth;
    std::string name_;
};

} // namespace PHOENIX
